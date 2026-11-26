"""Token-based prompt-to-LoRA generators with a switchable backbone (BACKBONES, 2026-11-26).

Spec: ``dflash_port/backbones/PLAN.md`` §2–§3. One output token per (layer,
module type, rank index); a backbone maps condition tokens and output tokens to
output-token states; a per-type unembedding writes row j of A and column j of B
for each token. A static float32 path (A0, B0) is added, and the unembedding is
zero-initialised, so at initialisation the generator is exactly a static LoRA.

Backbones (``Architecture.backbone``):

- ``mlp`` (M): per-token residual MLP on [concat(condition tokens); u].
- ``attn_self`` (A1): self-attention over [condition tokens; output tokens].
- ``attn_cross`` (A2): self-attention among output tokens + cross-attention to
  the condition tokens.
- ``attn_crossonly`` (A3): cross-attention only.
- ``denoise`` (D3): the A1 network with adaLN-Zero step conditioning, applied K
  times to noisy start states, trained end to end through the KL loss.
- ``conv1d`` (C1) / ``conv2d`` (C2): convolution over the output-token sequence /
  (module x rank) grid, FiLM-conditioned on the mean condition token.
- ``hyperconv`` (C3): DnD-style hyper-convolution over the raw summary laid
  out as an image (verifier layers = channels).
"""

from __future__ import annotations

import math
import zlib

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from speculators.generator.config import Architecture
from speculators.generator.model import SUMMARY_NDIM, LoRAGenerator

# Default depths (PLAN §3; D3 and C3 corrected from the budget, see PLAN §10).
DEFAULT_DEPTH = {
    "mlp": 36,
    "attn_self": 24,
    "attn_cross": 20,
    "attn_crossonly": 24,
    "denoise": 17,
    "conv1d": 22,
    "conv2d": 15,
    "hyperconv": 41,
}
MLP_WIDTH_FACTOR = 2  # M runs its residual stream at 2d
HYPER_RAMP = (8, 4, 2)  # C3 channel ramp d/8, d/4, d/2 (128, 256, 512 at d = 1024)


def _ln(width):
    return nn.LayerNorm(width)


class Attention(nn.Module):
    """Multi-head attention with SDPA; self-attention when ``kv`` is None."""

    def __init__(self, width, heads, *, cross=False):
        super().__init__()
        self.heads, self.cross = heads, cross
        if cross:
            self.q = nn.Linear(width, width)
            self.kv = nn.Linear(width, 2 * width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.last_weights = None  # set by probes (record_attention)
        self.record = False

    def _split(self, x):
        e, n, d = x.shape
        return x.view(e, n, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, kv=None):
        if self.cross:
            q, (k, v) = self.q(x), self.kv(kv).chunk(2, dim=-1)
        else:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        if self.record:  # probe path: explicit weights, mean over heads
            weights = torch.softmax(
                q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1
            )
            self.last_weights = weights.mean(1).detach().float()
            y = weights @ v
        else:
            y = functional.scaled_dot_product_attention(q, k, v)
        e, h, n, c = y.shape
        return self.out(y.transpose(1, 2).reshape(e, n, h * c))


class FeedForward(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        return self.fc2(functional.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm block: [self-attn] [cross-attn] MLP; optional adaLN-Zero (D3)."""

    def __init__(self, width, heads, *, self_attn=True, cross_attn=False, ada=False):
        super().__init__()
        self.self_attn = Attention(width, heads) if self_attn else None
        self.norm_self = _ln(width) if self_attn else None
        self.cross_attn = Attention(width, heads, cross=True) if cross_attn else None
        self.norm_cross = _ln(width) if cross_attn else None
        self.norm_mlp = _ln(width)
        self.mlp = FeedForward(width, 4 * width)
        self.ada = None
        if ada:  # DiT adaLN-Zero: shift, scale, gate for attention and MLP
            self.ada = nn.Linear(width, 6 * width)
            nn.init.zeros_(self.ada.weight)
            nn.init.zeros_(self.ada.bias)

    def forward(self, x, cond=None, step=None):
        if self.ada is not None:
            s1, c1, g1, s2, c2, g2 = self.ada(step)[:, None].chunk(6, dim=-1)
            h = self.norm_self(x) * (1 + c1) + s1
            x = x + g1 * self.self_attn(h)
            h = self.norm_mlp(x) * (1 + c2) + s2
            return x + g2 * self.mlp(h)
        if self.self_attn is not None:
            x = x + self.self_attn(self.norm_self(x))
        if self.cross_attn is not None:
            x = x + self.cross_attn(self.norm_cross(x), cond)
        return x + self.mlp(self.norm_mlp(x))


class Backbone(nn.Module):
    """forward(cond [E,C,d], out [E,T,d], summary=None) -> [E,T,d]."""

    reader_prefixes: tuple[str, ...] = ()
    checkpointing = False

    def run(self, block, *args):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)


class MLPBackbone(Backbone):
    """M: per-token residual MLP; the concat input is split into a condition
    part (reader) and a token part, which is the same linear map."""

    reader_prefixes = ("cond_in.",)

    def __init__(self, width, depth, condition_slots):
        super().__init__()
        hidden = MLP_WIDTH_FACTOR * width
        self.slots = condition_slots
        self.cond_in = nn.Linear(condition_slots * width, hidden, bias=False)
        self.tok_in = nn.Linear(width, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                _ln(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(depth)
        )
        self.norm = _ln(hidden)
        self.proj = nn.Linear(hidden, width)

    def forward(self, cond, out, summary=None):
        e, c, d = cond.shape
        # Several examples: average each of the 6 slots over examples (PLAN §10).
        slots = (
            cond.view(e, c // self.slots, self.slots, d)
            .mean(1)
            .reshape(e, self.slots * d)
        )
        x = self.tok_in(out) + self.cond_in(slots)[:, None]
        for block in self.blocks:
            x = x + self.run(block, x)
        return self.proj(self.norm(x))


class SelfAttnBackbone(Backbone):
    """A1: full attention over [condition tokens; output tokens]."""

    def __init__(self, width, depth, heads):
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads) for _ in range(depth)
        )

    def forward(self, cond, out, summary=None):
        x = torch.cat([cond, out], dim=1)
        for block in self.blocks:
            x = self.run(block, x)
        return x[:, cond.shape[1] :]


class CrossAttnBackbone(Backbone):
    """A2 (self_attn=True) / A3 (False): output tokens attend to the condition."""

    reader_prefixes = ("cond_norm.", "blocks.*.cross_attn.kv.")

    def __init__(self, width, depth, heads, *, self_attn):
        super().__init__()
        self.cond_norm = _ln(width)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads, self_attn=self_attn, cross_attn=True)
            for _ in range(depth)
        )

    def forward(self, cond, out, summary=None):
        cond = self.cond_norm(cond)
        x = out
        for block in self.blocks:
            x = self.run(block, x, cond)
        return x


class DenoiseBackbone(Backbone):
    """D3: x^{k+1} = net([c; x^k], k) for K steps from x^0 = u + sigma * eps.

    Training draws eps from the global RNG. Evaluation draws one fixed sample
    per row from a generator seeded by the row's summary bytes (+ ``noise_seed``),
    so evaluation is deterministic and independent of batching (PLAN §10)."""

    def __init__(self, width, depth, heads, steps, sigma):
        super().__init__()
        self.steps, self.sigma = steps, sigma
        self.eval_steps: int | None = None  # probes: evaluate with another K
        self.noise_seed = 0  # probes: other fixed noise samples
        self.step_embedding = nn.Embedding(steps, width)
        nn.init.normal_(self.step_embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads, ada=True) for _ in range(depth)
        )

    def noise(self, out, keys):
        if self.training or keys is None:
            return torch.randn_like(out)
        samples = []
        for key in keys:
            gen = torch.Generator().manual_seed(
                (key + 1000003 * self.noise_seed) % (2**63)
            )
            samples.append(
                torch.randn(out.shape[1:], generator=gen, dtype=torch.float32)
            )
        return torch.stack(samples).to(device=out.device, dtype=out.dtype)

    def forward(self, cond, out, summary=None, keys=None):
        x = out + self.sigma * self.noise(out, keys)
        steps = (
            self.steps if self.training or self.eval_steps is None else self.eval_steps
        )
        c = cond.shape[1]
        for k in range(steps):
            step = self.step_embedding.weight[min(k, self.steps - 1)].expand(
                x.shape[0], -1
            )
            h = torch.cat([cond, x], dim=1)
            for block in self.blocks:
                h = self.run(block, h, None, step)
            x = h[:, c:]
        return x


class FiLMConvBlock(nn.Module):
    """x + MLP(FiLM(LN(Conv(x)))) on channels-last tokens laid out as a grid."""

    def __init__(self, width, dims):
        super().__init__()
        conv = nn.Conv1d if dims == 1 else nn.Conv2d
        self.dims = dims
        self.conv = conv(width, width, 3, padding=1)
        self.norm = _ln(width)
        self.film = nn.Linear(width, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.mlp = FeedForward(width, 4 * width)

    def forward(self, x, g, grid):
        # x: [E, T, d]; grid: () for 1D, (rows, cols) for 2D.
        e, t, d = x.shape
        y = x.transpose(1, 2).reshape(e, d, *grid) if grid else x.transpose(1, 2)
        y = self.conv(y).reshape(e, d, t).transpose(1, 2)
        gamma, beta = self.film(g)[:, None].chunk(2, dim=-1)
        return x + self.mlp(self.norm(y) * (1 + gamma) + beta)


class ConvBackbone(Backbone):
    """C1 (dims=1, layer-major sequence) / C2 (dims=2, keys x rank grid)."""

    reader_prefixes = ("blocks.*.film.",)

    def __init__(self, width, depth, dims, grid):
        super().__init__()
        self.grid = grid if dims == 2 else ()  # noqa: PLR2004
        self.blocks = nn.ModuleList(FiLMConvBlock(width, dims) for _ in range(depth))

    def forward(self, cond, out, summary=None):
        g = cond.mean(1)
        x = out
        for block in self.blocks:
            x = self.run(block, x, g, self.grid)
        return x


class HyperConvBlock(nn.Module):
    """DnD Eq. 5: ConvL((ConvH(ConvW(x)) + ConvW(ConvH(x)) + b) / 3), GroupNorm, GELU."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv_w = nn.Conv2d(c_in, c_in, (1, 3), padding=(0, 1), bias=False)
        self.conv_h = nn.Conv2d(c_in, c_in, (3, 1), padding=(1, 0), bias=False)
        self.bias = nn.Parameter(torch.zeros(c_in, 1, 1))
        self.conv_l = nn.Conv2d(c_in, c_out, 1)
        self.norm = nn.GroupNorm(min(32, c_out), c_out)
        self.residual = c_in == c_out

    def forward(self, x):
        mixed = (
            self.conv_h(self.conv_w(x)) + self.conv_w(self.conv_h(x)) + self.bias
        ) / 3
        y = functional.gelu(self.norm(self.conv_l(mixed)))
        return x + y if self.residual else y


class HyperConvBackbone(Backbone):
    """C3: the summary as an image [E, layers + 1, H, W] (+ length channel)."""

    reader_prefixes = ("ramp.",)

    def __init__(self, width, depth, channels, grid):
        super().__init__()
        ramp = (channels, *(max(width // f, 1) for f in HYPER_RAMP), width)
        self.ramp = nn.ModuleList(
            HyperConvBlock(a, b) for a, b in zip(ramp[:-1], ramp[1:])
        )
        self.blocks = nn.ModuleList(HyperConvBlock(width, width) for _ in range(depth))
        self.pool = nn.AdaptiveAvgPool2d(grid)

    def forward(self, cond, out, summary=None):
        x = summary
        for block in self.ramp:
            x = self.run(block, x)
        for block in self.blocks:
            x = self.run(block, x)
        e, d = x.shape[:2]
        return self.pool(x).reshape(e, d, -1).transpose(1, 2) + out


class TokenLoRAGenerator(nn.Module):
    """PLAN §2: condition tokens -> backbone -> per-type unembedding (+ static path)."""

    def __init__(
        self,
        input_dim,
        shapes,
        rank,
        architecture=None,
        max_examples=8,
        *,
        feedback_dim=0,
        layout=None,
        head_sharing="per_module",
    ):
        super().__init__()
        cfg = architecture or Architecture()
        if cfg.backbone == "legacy":
            raise ValueError("TokenLoRAGenerator needs a non-legacy backbone")
        if feedback_dim:
            raise ValueError("Token backbones do not support feedback inputs")
        self.head_sharing = head_sharing  # recorded only: the unembedding is per type
        self.feedback_dim = 0
        self.backbone_name = cfg.backbone
        self.shapes, self.rank, self.max_examples = shapes, rank, max_examples
        self.layout = (
            dict(layout) if layout is not None else {k: (k, 0) for k in shapes}
        )
        if list(self.layout) != list(shapes):
            raise ValueError("Generator layout keys must equal shapes keys, in order")
        self.constant_input = cfg.input_mode == "constant"
        self.head_centering = False
        self.parameterization = "factors"
        self.module_types = list(dict.fromkeys(t for t, _ in self.layout.values()))
        layers = sorted({layer for _, layer in self.layout.values()})
        type_shapes = {}
        for key, (module_type, _) in self.layout.items():
            if type_shapes.setdefault(module_type, shapes[key]) != shapes[key]:
                raise ValueError(
                    f"Module type {module_type!r} has differing shapes across layers"
                )
        self.condition_layers = cfg.condition_layers
        if input_dim % self.condition_layers:
            raise ValueError(
                f"Summary width {input_dim} is not {self.condition_layers} verifier layers"
            )
        d = self.width = cfg.width
        self.layer_width = input_dim // self.condition_layers
        # Output tokens, layer-major, then type, then rank (PLAN §2.2).
        self.token_keys = sorted(
            shapes,
            key=lambda k: (
                self.layout[k][1],
                self.module_types.index(self.layout[k][0]),
            ),
        )
        self.n_tokens = len(self.token_keys) * rank
        self.register_buffer(
            "token_layer",
            torch.tensor(
                [layers.index(self.layout[k][1]) for k in self.token_keys]
            ).repeat_interleave(rank),
            persistent=False,
        )
        self.register_buffer(
            "token_type",
            torch.tensor(
                [self.module_types.index(self.layout[k][0]) for k in self.token_keys]
            ).repeat_interleave(rank),
            persistent=False,
        )
        self.register_buffer(
            "token_rank",
            torch.arange(rank).repeat(len(self.token_keys)),
            persistent=False,
        )
        # Condition projection (reader).
        hyper = cfg.backbone == "hyperconv"
        if not hyper:
            self.cond_proj = nn.Linear(self.layer_width, d)
            self.cond_norm = _ln(d)
            self.cond_layer = nn.Parameter(torch.randn(self.condition_layers, d) * 0.02)
            self.len_proj = nn.Linear(1, d)
        # Output position tables.
        self.pos_layer = nn.Parameter(torch.randn(len(layers), d) * 0.02)
        self.pos_type = nn.Parameter(torch.randn(len(self.module_types), d) * 0.02)
        self.pos_rank = nn.Parameter(torch.randn(rank, d) * 0.02)
        depth = cfg.depth or DEFAULT_DEPTH[cfg.backbone]
        self.depth = depth
        slots = self.condition_layers + 1
        if cfg.backbone == "mlp":
            self.backbone = MLPBackbone(d, depth, slots)
        elif cfg.backbone == "attn_self":
            self.backbone = SelfAttnBackbone(d, depth, cfg.heads)
        elif cfg.backbone in {"attn_cross", "attn_crossonly"}:
            self.backbone = CrossAttnBackbone(
                d, depth, cfg.heads, self_attn=cfg.backbone == "attn_cross"
            )
        elif cfg.backbone == "denoise":
            self.backbone = DenoiseBackbone(
                d, depth, cfg.heads, cfg.denoise_steps, cfg.denoise_sigma
            )
        elif cfg.backbone in {"conv1d", "conv2d"}:
            dims = 1 if cfg.backbone == "conv1d" else 2
            self.backbone = ConvBackbone(d, depth, dims, (len(self.token_keys), rank))
        else:
            side = math.isqrt(self.layer_width)
            if side * side != self.layer_width:
                raise ValueError("hyperconv needs a square per-layer summary width")
            self.image_side = side
            self.backbone = HyperConvBackbone(
                d, depth, slots, (len(self.token_keys), rank)
            )
        self.backbone.checkpointing = cfg.checkpointing
        # Unembedding per module type, zero-initialised (PLAN §2.3–2.4).
        self.unembed_multiplier = cfg.unembed_multiplier
        self.out_norm = _ln(d)
        self.unembed = nn.ModuleDict()
        for module_type, (in_f, out_f) in type_shapes.items():
            lin = nn.Linear(d, in_f + out_f)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.unembed[module_type] = lin
        # Static path: float32 masters, initialised as a static LoRA.
        self.static_a = nn.ParameterDict()
        self.static_b = nn.ParameterDict()
        for key, (in_f, out_f) in shapes.items():
            a = torch.empty(rank, in_f, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.static_a[key] = nn.Parameter(a)
            self.static_b[key] = nn.Parameter(
                torch.zeros(out_f, rank, dtype=torch.float32)
            )

    # ------------------------------------------------------------ dtype / groups
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for param in (*self.static_a.values(), *self.static_b.values()):
            if param.dtype != torch.float32:
                param.data = param.data.float()
                if param.grad is not None:
                    param.grad = param.grad.float()
        return self

    def diagnostic_groups(self):
        """`{parameter name: group}` with groups reader, backbone, unembed, static."""
        import fnmatch  # noqa: PLC0415

        groups = {}
        for name, _ in self.named_parameters():
            if name.startswith(("static_a.", "static_b.")):
                group = "static"
            elif name.startswith(("unembed.", "out_norm.")):
                group = "unembed"
            elif name.startswith(
                ("cond_proj.", "cond_norm.", "cond_layer", "len_proj.")
            ):
                group = "reader"
            elif name.startswith("backbone.") and any(
                fnmatch.fnmatch(name[len("backbone.") :], p + "*")
                for p in self.backbone.reader_prefixes
            ):
                group = "reader"
            else:
                group = "backbone"
            groups[name] = group
        return groups

    def parameter_counts(self):
        counts = {}
        for name, group in self.diagnostic_groups().items():
            counts[group] = counts.get(group, 0) + self.get_parameter(name).numel()
        # The whole backbone module (PLAN §2.5 budget), including its reader parts.
        counts["backbone_module"] = sum(p.numel() for p in self.backbone.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts

    @property
    def dtype(self):
        return self.pos_rank.dtype

    # --------------------------------------------------------------- inputs
    def _check(self, summaries, lengths):
        count = summaries.shape[0]
        if summaries.ndim != SUMMARY_NDIM or not 1 <= count <= self.max_examples:
            raise ValueError(f"Expected 1–{self.max_examples} conditioning examples")
        if lengths.shape != (count,) or torch.any(lengths <= 0):
            raise ValueError("Each conditioning example needs a positive prompt length")
        if self.constant_input:
            summaries, lengths = torch.zeros_like(summaries), torch.ones_like(lengths)
        return summaries, lengths

    def condition_tokens(self, summaries, lengths):
        """[n, input_dim], [n] -> [6n, d]: 5 layer tokens + 1 length token per example."""
        n = summaries.shape[0]
        layers = summaries.to(self.dtype).view(n, self.condition_layers, self.layer_width)
        tokens = self.cond_norm(self.cond_proj(layers)) + self.cond_layer
        length = self.len_proj(lengths.float().log1p().to(self.dtype)[:, None])[:, None]
        return torch.cat([tokens, length], dim=1).reshape(
            n * (self.condition_layers + 1), -1
        )

    def condition_image(self, summaries, lengths):
        """C3 input [layers + 1, side, side]; several examples are averaged."""
        n, s = summaries.shape[0], self.image_side
        image = summaries.to(self.dtype).view(n, self.condition_layers, s, s)
        length = (
            lengths.float().log1p().to(self.dtype).view(n, 1, 1, 1).expand(n, 1, s, s)
        )
        return torch.cat([image, length], dim=1).mean(0)

    def output_tokens(self, count):
        u = (
            self.pos_layer[self.token_layer]
            + self.pos_type[self.token_type]
            + self.pos_rank[self.token_rank]
        )
        return u.expand(count, -1, -1)

    @staticmethod
    def context_key(summaries, lengths):
        """Deterministic per-row key (D3 evaluation noise) from the context's bytes."""
        data = summaries.detach().float().cpu().contiguous().numpy().tobytes()
        data += lengths.detach().cpu().contiguous().numpy().tobytes()
        return zlib.crc32(data)

    # --------------------------------------------------------------- forward
    def forward(self, summaries, lengths, feedback=None):
        out = self.forward_cohorts([(summaries, lengths)], feedback)
        return {k: (a[0], b[0]) for k, (a, b) in out.items()}

    def forward_cohorts(self, contexts, feedback=None):
        """Independent contexts -> {key: (A[E,r,in], B[E,out,r])}; never pools across cohorts."""
        if feedback is not None:
            raise ValueError("This generator was trained without feedback inputs")
        if not contexts:
            raise ValueError("At least one conditioning cohort is required")
        checked = [self._check(s, n) for s, n in contexts]
        # Group cohorts by example count (equal token counts), run each group.
        groups: dict[int, list[int]] = {}
        for i, (s, _) in enumerate(checked):
            groups.setdefault(s.shape[0], []).append(i)
        states = [None] * len(checked)
        for members in groups.values():
            hidden = self._backbone(
                [checked[i] for i in members], [contexts[i] for i in members]
            )
            for j, i in enumerate(members):
                states[i] = hidden[j]
        return self.unembed_states(torch.stack(states))

    def _backbone(self, checked, raw):
        out = self.output_tokens(len(checked))
        if self.backbone_name == "hyperconv":
            image = torch.stack([self.condition_image(s, n) for s, n in checked])
            return self.backbone(None, out, image)
        cond = torch.stack([self.condition_tokens(s, n) for s, n in checked])
        if self.backbone_name == "denoise":
            keys = None if self.training else [self.context_key(s, n) for s, n in raw]
            return self.backbone(cond, out, keys=keys)
        return self.backbone(cond, out)

    def unembed_states(self, hidden):
        """[E, T, d] output-token states -> factor dict (static path added)."""
        e = hidden.shape[0]
        hidden = self.out_norm(hidden)
        rank, n_keys = self.rank, len(self.token_keys)
        per_key = hidden.view(e, n_keys, rank, -1)
        result = {}
        for module_type, lin in self.unembed.items():
            idx = [
                i
                for i, k in enumerate(self.token_keys)
                if self.layout[k][0] == module_type
            ]
            values = lin(per_key[:, idx])  # [E, layers, r, in + out]
            if self.unembed_multiplier != 1.0:
                values = values * self.unembed_multiplier
            in_f = self.shapes[self.token_keys[idx[0]]][0]
            for pos, i in enumerate(idx):
                key = self.token_keys[i]
                delta_a = values[:, pos, :, :in_f]  # [E, r, in]: row j of A
                delta_b = values[:, pos, :, in_f:].transpose(
                    1, 2
                )  # [E, out, r]: column j of B
                result[key] = (
                    self.static_a[key] + delta_a.float(),
                    self.static_b[key] + delta_b.float(),
                )
        return {key: result[key] for key in self.shapes}

    def prompt_free_factors(self):
        """The static path (A0, B0): the part of every LoRA that ignores the prompt."""
        return {key: (self.static_a[key], self.static_b[key]) for key in self.shapes}


def build_generator(
    input_dim, shapes, rank, architecture=None, max_examples=8, **kwargs
):
    """LoRAGenerator for backbone 'legacy' (default), else TokenLoRAGenerator."""
    cfg = architecture or Architecture()
    cls = LoRAGenerator if cfg.backbone == "legacy" else TokenLoRAGenerator
    return cls(input_dim, shapes, rank, cfg, max_examples, **kwargs)
