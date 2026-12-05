"""Parity of our TTS pieces with the authors' code (TTSCMP V2–V4). Run in the authors' venv, where `sglang` is their
fork (github.com/avinkumarUT/test-time-speculation @ bee77c8):

    CUDA_VISIBLE_DEVICES=1 /workspace/yusuf/dyn-spec/external/tts/venv/bin/python \
        scripts/dflash_port/ttscmp/tests/test_parity.py

V2  `tts_vendor.compute_loss` (lk and kl) equals `DFlashTTSState.compute_loss`: values and gradients.
V3  `tts_harness.block_hidden` over a `ContextCache` equals `reference_forward`, the authors' independent float64
    DFlash block forward (copied below from test/registered/spec/dflash_tts/test_dflash_block_forward.py, which
    cannot be imported: it runs its tests at import). Their test #1 checks `DFlashBlockForward` against the same
    function, so this ties our forward to theirs. Forward and every weight gradient; the cache's K/V against the same
    helpers.
V4  Five updates of `tts_vendor.TTSUpdater` (fp32 masters, clip, Adam, bf16 write-back) equal five
    `DFlashTTSState.step` calls of the authors' state on the same bf16 toy drafter: bit-equal weights after every
    step; lr = 0 leaves the weights bit-equal; `reset` restores them bit-exactly.
V4f Our fused-Adam option against their foreach Adam at the optimizer level (identical gradients): masters within
    1e-3 of the update, <= 0.1 % of bf16 elements differ. End-to-end on real rows: PROGRESS (V4f-e2e).
"""

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SGLANG_USE_CPU_ENGINE", "1")

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import tts_harness as H  # noqa: E402
import tts_vendor as V  # noqa: E402
from sglang.srt.speculative.dflash_tts import DFlashTTSConfig, DFlashTTSState  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTER, LAYERS, VOCAB, EPS, ROPE_THETA = 32, 4, 2, 8, 48, 3, 64, 1e-6, 10000.0
FAILS = []


def check(name, cond, extra=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{(' — ' + extra) if extra else ''}")
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------- toy drafter (our names)
class ToyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim, self.scaling = HEAD_DIM, HEAD_DIM ** -0.5
        self.q_proj = nn.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)
        self.q_norm = Qwen3RMSNorm(HEAD_DIM, eps=EPS)
        self.k_norm = Qwen3RMSNorm(HEAD_DIM, eps=EPS)


class ToyLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = ToyAttn()
        self.mlp = Qwen3MLP(cfg)
        self.input_layernorm = Qwen3RMSNorm(HIDDEN, eps=EPS)
        self.post_attention_layernorm = Qwen3RMSNorm(HIDDEN, eps=EPS)


class ToyDrafter(nn.Module):
    """The attributes `tts_harness` reads, with the HF Qwen3 classes our DFlash model is built from."""

    mask_token_id = VOCAB - 1

    def __init__(self, seed=0, dtype=torch.float32):
        super().__init__()
        cfg = Qwen3Config(hidden_size=HIDDEN, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                          head_dim=HEAD_DIM, intermediate_size=INTER, rms_norm_eps=EPS, hidden_act="silu",
                          rope_theta=ROPE_THETA, max_position_embeddings=4096)
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([ToyLayer(cfg) for _ in range(LAYERS)])
        self.norm = Qwen3RMSNorm(HIDDEN, eps=EPS)
        self.rotary_emb = Qwen3RotaryEmbedding(cfg)
        self.fc = nn.Linear(2 * HIDDEN, HIDDEN, bias=False)
        self.hidden_norm = Qwen3RMSNorm(HIDDEN, eps=EPS)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith("norm.weight") or "layernorm" in name:
                    p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
        self.to(DEV, dtype)


# ------------------------------------------------------- the authors' reference (test_dflash_block_forward.py, copied)
def _rms_norm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def _rope(x, positions):
    """Neox-style RoPE on [n, heads, head_dim] at absolute `positions`."""
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(half, dtype=torch.float64) / half))
    angles = positions.double()[:, None] * inv_freq[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def reference_forward(weights, embeds, positions, prefix_k, prefix_v):
    """Hidden states [B, hidden] of one request's block, in float64 (full-attention layers)."""
    n = embeds.shape[0]
    prefix_len = prefix_k.shape[1]
    num_rep = HEADS // KV_HEADS
    h = embeds.double()
    for layer_id in range(LAYERS):
        pre = f"layers.{layer_id}."
        x = _rms_norm(h, weights[pre + "input_layernorm.weight"])
        qkv = x @ weights[pre + "self_attn.qkv_proj.weight"].T
        q, k, v = qkv.split([HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM], dim=-1)
        q = _rms_norm(q.view(n, HEADS, HEAD_DIM), weights[pre + "self_attn.q_norm.weight"])
        k = _rms_norm(k.view(n, KV_HEADS, HEAD_DIM), weights[pre + "self_attn.k_norm.weight"])
        q, k = _rope(q, positions), _rope(k, positions)
        v = v.view(n, KV_HEADS, HEAD_DIM)
        keys = torch.cat([prefix_k[layer_id].double(), k])
        values = torch.cat([prefix_v[layer_id].double(), v])
        allowed = torch.ones(n, prefix_len + n, dtype=torch.bool)
        out = torch.zeros(n, HEADS, HEAD_DIM, dtype=torch.float64)
        for head in range(HEADS):
            kv_head = head // num_rep
            scores = q[:, head] @ keys[:, kv_head].T / math.sqrt(HEAD_DIM)
            scores = scores.masked_fill(~allowed, float("-inf"))
            out[:, head] = torch.softmax(scores, dim=-1) @ values[:, kv_head]
        h = h + out.reshape(n, HEADS * HEAD_DIM) @ weights[pre + "self_attn.o_proj.weight"].T
        x = _rms_norm(h, weights[pre + "post_attention_layernorm.weight"])
        gate, up = (x @ weights[pre + "mlp.gate_up_proj.weight"].T).chunk(2, dim=-1)
        h = h + (F.silu(gate) * up) @ weights[pre + "mlp.down_proj.weight"].T
    return _rms_norm(h, weights["norm.weight"])


def fused_weights(model):
    """Our separate projections in the fused SGLang layout the reference reads, float64 leaves on CPU."""
    w = {}
    for i, layer in enumerate(model.layers):
        a, m, pre = layer.self_attn, layer.mlp, f"layers.{i}."
        w[pre + "input_layernorm.weight"] = layer.input_layernorm.weight
        w[pre + "post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight
        w[pre + "self_attn.qkv_proj.weight"] = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight])
        w[pre + "self_attn.q_norm.weight"] = a.q_norm.weight
        w[pre + "self_attn.k_norm.weight"] = a.k_norm.weight
        w[pre + "self_attn.o_proj.weight"] = a.o_proj.weight
        w[pre + "mlp.gate_up_proj.weight"] = torch.cat([m.gate_proj.weight, m.up_proj.weight])
        w[pre + "mlp.down_proj.weight"] = m.down_proj.weight
    w["norm.weight"] = model.norm.weight
    return {k: v.detach().double().cpu().requires_grad_(True) for k, v in w.items()}


def rel(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


# ----------------------------------------------------------------------------------------------------------- V2
def v2():
    print("\n[V2] vendored compute_loss vs DFlashTTSState.compute_loss")
    torch.manual_seed(1)
    B, Hd, Vc = 16, 24, 500
    hid = torch.randn(1, B, Hd, device=DEV) * 2
    tgt = torch.randn(B, Vc, device=DEV) * 3
    head = torch.randn(Vc, Hd, device=DEV) / 4
    for loss in ("lk", "kl"):
        cfg = V.TTSConfig(tts_loss=loss, tts_lambda=0.7, pos_weight_gamma=7.0)
        theirs_cfg = DFlashTTSConfig(enable=True, tts_loss=loss, tts_lambda=0.7, pos_weight_gamma=7.0)
        stub = SimpleNamespace(cfg=theirs_cfg, tp_size=1)
        stub._position_weights = lambda n, d, s=stub: DFlashTTSState._position_weights(s, n, d)
        h1 = hid.clone().requires_grad_(True)
        h2 = hid.clone().requires_grad_(True)
        a = V.compute_loss(cfg, draft_hidden=h1, target_logits=tgt, lm_head_weight=head)
        b = DFlashTTSState.compute_loss(stub, draft_hidden=h2, target_logits=tgt, lm_head_weight=head)
        la, lb = V.total_loss(cfg, *a), (b[0] if b[1] is None else 0.7 * b[0] + 0.3 * b[1])
        la.backward()
        lb.backward()
        check(f"{loss}: loss equal", torch.equal(la, lb), f"{float(la):.6f} vs {float(lb):.6f}")
        check(f"{loss}: grad equal", torch.equal(h1.grad, h2.grad))
    w = V.position_weights(15, 7.0, "cpu")
    check("weights exp(-k/7), k = 0..14", torch.allclose(w, torch.exp(-torch.arange(15.0) / 7)))


# ----------------------------------------------------------------------------------------------------------- V3
def v3():
    print("\n[V3] block_hidden + ContextCache vs the authors' float64 reference_forward")
    model = ToyDrafter(seed=3)
    T, prompt, anchor = 70, 20, 41
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, VOCAB - 1, (T,), generator=g).to(DEV)
    feats = torch.randn(T, 2 * HIDDEN, generator=g).to(DEV)
    with torch.no_grad():
        fc_out = model.hidden_norm(model.fc(feats))
    cache = H.ContextCache(model, fc_out)
    cache.append(0, prompt)
    cache.append(prompt, anchor)  # two appends (the walk appends per round)

    # Cache K/V against the reference helpers.
    ok_k, ok_v = [], []
    pos = torch.arange(anchor)
    for i, layer in enumerate(model.layers):
        a = layer.self_attn
        x = fc_out[:anchor].double().cpu()
        k = _rope(_rms_norm((x @ a.k_proj.weight.double().cpu().T).view(anchor, KV_HEADS, HEAD_DIM),
                            a.k_norm.weight.double().cpu()), pos)
        v = (x @ a.v_proj.weight.double().cpu().T).view(anchor, KV_HEADS, HEAD_DIM)
        ok_k.append(rel(cache.k[i, :, :anchor].transpose(0, 1), k))
        ok_v.append(rel(cache.v[i, :, :anchor].transpose(0, 1), v))
    check("cache K = k_norm(k_proj(fc_out)) + RoPE", max(ok_k) < 1e-5, f"max rel {max(ok_k):.2e}")
    check("cache V = v_proj(fc_out)", max(ok_v) < 1e-5, f"max rel {max(ok_v):.2e}")

    # Forward.
    with torch.enable_grad():
        hid = H.block_hidden(model, cache, ids, anchor)
    w = fused_weights(model)
    toks = torch.full((H.BLOCK,), model.mask_token_id, dtype=torch.long, device=DEV)
    toks[0] = ids[anchor]
    embeds = model.embed_tokens(toks).detach().double().cpu()
    pk = cache.k[:, :, :anchor].transpose(1, 2).double().cpu()  # [layers, P, kv_heads, d]
    pv = cache.v[:, :, :anchor].transpose(1, 2).double().cpu()
    ref = reference_forward(w, embeds, torch.arange(anchor, anchor + H.BLOCK), pk, pv)
    check("forward", rel(hid, ref) < 1e-5, f"max rel {rel(hid, ref):.2e}")

    # Gradients of every weight, through a fixed random projection of the output.
    R = torch.randn(ref.shape, generator=g, dtype=torch.float64)
    (hid.double().cpu() * R).sum().backward()
    (ref * R).sum().backward()
    worst = 0.0
    for i, layer in enumerate(model.layers):
        a, m, pre = layer.self_attn, layer.mlp, f"layers.{i}."
        q, k, v = w[pre + "self_attn.qkv_proj.weight"].grad.split([HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM,
                                                                     KV_HEADS * HEAD_DIM])
        gt, up = w[pre + "mlp.gate_up_proj.weight"].grad.chunk(2)
        pairs = [(a.q_proj.weight.grad, q), (a.k_proj.weight.grad, k), (a.v_proj.weight.grad, v),
                 (a.o_proj.weight.grad, w[pre + "self_attn.o_proj.weight"].grad),
                 (a.q_norm.weight.grad, w[pre + "self_attn.q_norm.weight"].grad),
                 (a.k_norm.weight.grad, w[pre + "self_attn.k_norm.weight"].grad),
                 (m.gate_proj.weight.grad, gt), (m.up_proj.weight.grad, up),
                 (m.down_proj.weight.grad, w[pre + "mlp.down_proj.weight"].grad),
                 (layer.input_layernorm.weight.grad, w[pre + "input_layernorm.weight"].grad),
                 (layer.post_attention_layernorm.weight.grad, w[pre + "post_attention_layernorm.weight"].grad)]
        worst = max([worst] + [rel(ours, theirs) for ours, theirs in pairs])
    worst = max(worst, rel(model.norm.weight.grad, w["norm.weight"].grad))
    check("gradients of all block weights", worst < 1e-4, f"max rel {worst:.2e}")
    check("no gradient to fc / hidden_norm (context path is constant)",
          model.fc.weight.grad is None and model.hidden_norm.weight.grad is None)
    names = {id(p) for p in H.trainable_parameters(model)}
    reached = {id(p) for p in model.parameters() if p.grad is not None}
    check("trainable_parameters = the parameters the block reaches (minus the embedding)",
          reached - {id(model.embed_tokens.weight)} == names)


# ----------------------------------------------------------------------------------------------------------- V4
class Trainable(nn.Module):
    """The parameters both states hold: the decoder layers and the final norm (shared with the drafter)."""

    def __init__(self, model):
        super().__init__()
        self.layers, self.norm = model.layers, model.norm


def v4():
    print("\n[V4] TTSUpdater vs DFlashTTSState.step, bf16 toy drafter, fp32 masters")
    lr = 3e-3  # large enough that bf16 weights move every step
    ours_m, theirs_m = ToyDrafter(seed=5, dtype=torch.bfloat16), ToyDrafter(seed=5, dtype=torch.bfloat16)
    for m in (ours_m, theirs_m):
        m.requires_grad_(False)
    g = torch.Generator().manual_seed(6)
    T, prompt = 90, 30
    ids = torch.randint(0, VOCAB - 1, (T,), generator=g).to(DEV)
    feats = torch.randn(T, 2 * HIDDEN, generator=g).to(DEV, torch.bfloat16)
    cfg = V.TTSConfig(lr=lr, tts_loss="lk", freq=1, grad_clip=1.0)
    upd = V.TTSUpdater(cfg, H.trainable_parameters(ours_m))
    for p in H.trainable_parameters(ours_m):
        p.requires_grad_(True)
    st = DFlashTTSState(draft_model=Trainable(theirs_m),
                        config=DFlashTTSConfig(enable=True, lr=lr, tts_loss="lk", freq=1, grad_clip=1.0,
                                               async_step=False, optimizer_dtype="float32"),
                        device=DEV)
    pretrained = [p.detach().clone() for p in H.trainable_parameters(ours_m)]

    def caches(m):
        with torch.no_grad():
            fc_out = m.hidden_norm(m.fc(feats))
        c = H.ContextCache(m, fc_out)
        c.append(0, prompt)
        return c

    c1, c2 = caches(ours_m), caches(theirs_m)
    equal_steps = []
    a = prompt
    for _ in range(5):
        tgt = torch.randn(H.BLOCK, VOCAB, generator=g).to(DEV) * 3
        with torch.enable_grad():
            h1 = H.block_hidden(ours_m, c1, ids, a)
            h2 = H.block_hidden(theirs_m, c2, ids, a)
        upd.backward_and_step(V.total_loss(cfg, *V.compute_loss(cfg, draft_hidden=h1[None], target_logits=tgt,
                                                                lm_head_weight=ours_m.lm_head.weight)))
        st.step(draft_hidden=h2[None], target_logits=tgt, lm_head_weight=theirs_m.lm_head.weight)
        st.wait_for_pending()
        equal_steps.append(all(torch.equal(p, q) for p, q in zip(H.trainable_parameters(ours_m),
                                                                   H.trainable_parameters(theirs_m))))
        c1.append(a, a + 5)  # the walk appends the round's committed tokens with the pre-update weights ...
        c2.append(a, a + 5)  # ... here after it; both sides alike, which is what the parity needs
        a += 5
    check("5 updates: bf16 weights bit-equal after every step", all(equal_steps), str(equal_steps))
    moved = sum(not torch.equal(p, q) for p, q in zip(H.trainable_parameters(ours_m), pretrained))
    check("updates moved the weights", moved > 0, f"{moved} tensors changed")
    upd.reset()
    check("reset restores the pretrained weights bit-exactly",
          all(torch.equal(p, q) for p, q in zip(H.trainable_parameters(ours_m), pretrained)))
    zero = V.TTSUpdater(V.TTSConfig(lr=0.0), H.trainable_parameters(ours_m))
    with torch.enable_grad():
        h = H.block_hidden(ours_m, c1, ids, a)
    zero.backward_and_step(V.compute_loss(cfg, draft_hidden=h[None], target_logits=tgt,
                                          lm_head_weight=ours_m.lm_head.weight)[0])
    check("lr = 0 leaves the weights bit-equal",
          all(torch.equal(p, q) for p, q in zip(H.trainable_parameters(ours_m), pretrained)))


def v4f():
    """V4f (2026-12-05): our fused-Adam option (`TTSConfig(fused_adam=True)`) against the authors' foreach Adam.
    Not bit-equal by construction, so two checks:
    (a) optimizer level, identical gradient sequences (50 steps, lr 3e-3 and 1e-5): the fp32 masters agree to
        <= 1e-3 of the largest update and <= 0.1 % of bf16-rounded elements differ;
    (b) informational: the toy drafter's trajectory over 20 steps (gradients depend on the weights, so single-ulp
        differences compound on this 30K-parameter toy at lr 3e-3; measured 2026-12-05: most bf16 elements differ
        after 20 steps). The end-to-end check on real rows is V4f-e2e in PROGRESS (τ on finished rows).
    """
    print("\n[V4f] fused Adam (ours) vs foreach Adam (theirs)")
    torch.manual_seed(0)
    shapes = [(512, 512), (512,), (1536, 512)]
    p0 = [torch.randn(s, device=DEV) * 0.02 for s in shapes]
    for lr in (3e-3, 1e-5):
        a = [p.clone().requires_grad_(True) for p in p0]
        b = [p.clone().requires_grad_(True) for p in p0]
        oa = torch.optim.Adam(a, lr=lr)
        ob = V.TTSUpdater(V.TTSConfig(lr=lr, fused_adam=True), b)._optimizer  # the optimizer TTSUpdater builds
        worst_rel = worst_frac = 0.0
        for _ in range(50):
            for x, y in zip(a, b):
                gg = torch.randn_like(x) * 1e-3
                x.grad, y.grad = gg.clone(), gg.clone()
            oa.step()
            ob.step()
            worst_rel = max(worst_rel, max(((x - y).abs().max() / (x - q).abs().max()).item()
                                           for x, y, q in zip(a, b, p0)))
            worst_frac = max(worst_frac, sum(int((x.bfloat16() != y.bfloat16()).sum()) for x, y in zip(a, b))
                             / sum(x.numel() for x in a))
        check(f"lr {lr:g}: fused uses fused kernel", ob.defaults.get("fused") is True)
        check(f"lr {lr:g}: masters agree to <= 1e-3 of the update", worst_rel <= 1e-3, f"worst {worst_rel:.2e}")
        check(f"lr {lr:g}: <= 0.1 % bf16 elements differ", worst_frac <= 1e-3, f"worst {100 * worst_frac:.4f} %")

if __name__ == "__main__":
    print(f"device {DEV}, torch {torch.__version__}")
    v2()
    v3()
    v4()
    v4f()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
