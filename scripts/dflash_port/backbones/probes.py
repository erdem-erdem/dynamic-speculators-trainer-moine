"""BACKBONES §7.6 mechanism probes for the token backbones.

    CUDA_VISIBLE_DEVICES=0 python scripts/dflash_port/backbones/probes.py RECIPE --tier T PROBE \
        --out output/dflash-lora/backbones/probes/<probe>_<arm>.json [--per-category N]

PROBE (validation rows, N per domain; default 100 = 600 rows):

- attention  (A1, A2, A3) attention from output tokens to the condition tokens, per module type and block (which
             verifier layer each module type reads), and for A1/A2 the output<->output attention mass grouped by
             (layer, type) key (block structure = coordination); averaged over rows.
- denoise    (D3) LoRA spread over noise seeds 0-2 for the same prompt (‖ΔW_s − ΔW_s'‖ / ‖ΔW‖) vs the spread across
             prompts, and τ for seeds 0, 1, 2 and for K = 1, 2, 4 refinement steps (no retraining).
- film       (C1, C2) FiLM γ/β spread across prompts per block (prompt-dependent part) and singular-value spectra
             of the conv kernels (effective rank, top values).
- hyperconv  (C3) activation norms per stage, and Δτ when one input channel (verifier layer, or the length) is
             zeroed (default 100 rows: --per-category 17).
- mlp        (M) per-token output variance across prompts, grouped by (layer, type).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gendiag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from dynamism import gram_stats  # noqa: E402

PROBES = {
    "attention": ("attn_self", "attn_cross", "attn_crossonly"),
    "denoise": ("denoise",),
    "film": ("conv1d", "conv2d"),
    "hyperconv": ("hyperconv",),
    "mlp": ("mlp",),
}


def rows_per_category(runtime, job, per_category):
    rows = C.eval_rows(runtime, job, "val")
    by_cat: dict[str, list] = {}
    for subset, row in rows:
        by_cat.setdefault(C.category(subset), []).append((subset, row))
    return [x for cat in sorted(by_cat) for x in by_cat[cat][:per_category]]


def contexts(runtime, rows):
    return [runtime.corpus.context([r], "last", runtime.device) for _, r in rows]


def key_groups(gen):
    """Token index -> (layer, type) key index, in the token order of the generator."""
    return torch.arange(len(gen.token_keys)).repeat_interleave(gen.rank)


@torch.no_grad()
def tau(runtime, rows, factor_fn):
    records = [C.row_counts(runtime, row, factor_fn(i, ctx)) for i, (ctx, (_, row)) in
               enumerate(zip(contexts(runtime, rows), rows, strict=True))]
    return records, C.headline(records, rows, "eal")[0]


# ------------------------------------------------------------------ attention
@torch.no_grad()
def probe_attention(runtime, gen, rows, _args):
    attn = [(i, b) for i, b in enumerate(gen.backbone.blocks)]
    for _, block in attn:
        for module in (block.self_attn, block.cross_attn):
            if module is not None:
                module.record = True
    keys = key_groups(gen).to(runtime.device)
    n_keys, n_types = len(gen.token_keys), len(gen.module_types)
    type_of_key = torch.tensor([gen.module_types.index(gen.layout[k][0]) for k in gen.token_keys], device=runtime.device)
    c = gen.condition_layers + 1
    to_cond = None  # [blocks, types, c]
    coord = None  # [blocks, n_keys, n_keys]
    for ctx in contexts(runtime, rows):
        gen(*ctx)
        per_block_cond, per_block_coord = [], []
        for _, block in attn:
            if gen.backbone_name == "attn_self":
                w = block.self_attn.last_weights[0]  # [c + T, c + T]
                cond_w, out_w = w[c:, :c], w[c:, c:]
            else:
                cond_w = block.cross_attn.last_weights[0]  # [T, c]
                out_w = block.self_attn.last_weights[0] if block.self_attn is not None else None
            per_key = torch.zeros(n_keys, cond_w.shape[1], device=cond_w.device).index_add_(0, keys, cond_w) / gen.rank
            per_type = torch.zeros(n_types, cond_w.shape[1], device=cond_w.device).index_add_(0, type_of_key, per_key)
            per_type /= torch.bincount(type_of_key, minlength=n_types)[:, None]
            per_block_cond.append(per_type)
            if out_w is not None:
                g = torch.zeros(n_keys, out_w.shape[1], device=out_w.device).index_add_(0, keys, out_w)
                g = torch.zeros(n_keys, n_keys, device=out_w.device).index_add_(1, keys, g) / gen.rank
                per_block_coord.append(g)
        stack = torch.stack(per_block_cond)
        to_cond = stack if to_cond is None else to_cond + stack
        if per_block_coord:
            stack = torch.stack(per_block_coord)
            coord = stack if coord is None else coord + stack
    for _, block in attn:
        for module in (block.self_attn, block.cross_attn):
            if module is not None:
                module.record, module.last_weights = False, None
    n = len(rows)
    to_cond = to_cond / n
    labels = [f"layer{i}" for i in range(gen.condition_layers)] + ["length"]
    out = {
        "condition_tokens": labels,
        "module_types": gen.module_types,
        "to_condition_per_block": to_cond.tolist(),  # [blocks][types][condition token]
        "to_condition_mean": to_cond.mean(0).tolist(),
        # In A1 output tokens also attend to each other; the share that goes to condition tokens at all:
        "condition_mass_per_block": to_cond.sum(-1).mean(-1).tolist(),
    }
    if coord is not None:
        coord = coord / n  # rows sum to the output<->output mass of each key
        diag = coord.diagonal(dim1=1, dim2=2)
        same_layer = torch.tensor([[gen.layout[a][1] == gen.layout[b][1] for b in gen.token_keys]
                                   for a in gen.token_keys], device=coord.device)
        same_type = torch.tensor([[gen.layout[a][0] == gen.layout[b][0] for b in gen.token_keys]
                                  for a in gen.token_keys], device=coord.device)
        total = coord.sum((-2, -1)).clamp_min(1e-30)
        out["coordination"] = {
            "keys": gen.token_keys,
            "mean_block_matrix": coord.mean(0).tolist(),
            "own_key_share_per_block": (diag.sum(-1) / total).tolist(),
            "same_layer_share_per_block": ((coord * same_layer).sum((-2, -1)) / total).tolist(),
            "same_type_share_per_block": ((coord * same_type).sum((-2, -1)) / total).tolist(),
            # Uniform attention would give: own key 1/keys, same layer layers^-1, same type types^-1.
            "uniform_reference": {"own_key": 1 / n_keys, "same_layer": 1 / len(set(v[1] for v in gen.layout.values())),
                                  "same_type": 1 / n_types},
        }
    return out


# -------------------------------------------------------------------- denoise
@torch.no_grad()
def probe_denoise(runtime, gen, rows, _args):
    from speculators.generator.offline_eval import gram  # noqa: PLC0415

    scales = C.scales(runtime)
    bb = gen.backbone
    ctxs = contexts(runtime, rows)
    labels = [C.category(s) for s, _ in rows]

    def generate(seed=0, steps=None):
        bb.noise_seed, bb.eval_steps = seed, steps
        out = []
        for start in range(0, len(ctxs), 18):
            chunk = ctxs[start:start + 18]
            f = gen.forward_cohorts(chunk)
            out += [{k: (a[i].float().cpu(), b[i].float().cpu()) for k, (a, b) in f.items()} for i in range(len(chunk))]
        return out

    by_seed = {s: generate(s) for s in (0, 1, 2)}
    # Seed spread per row: ‖ΔW_s − ΔW_s'‖² from the 3 x 3 Gram of that row's seeds (pooled over modules).
    seed_ratio = []
    for i in range(len(rows)):
        g = sum(gram([by_seed[s][i][k] for s in (0, 1, 2)], scales[k], runtime.device) for k in scales)
        pair = [(g[a, a] + g[b, b] - 2 * g[a, b]).clamp_min(0).sqrt() for a, b in ((0, 1), (0, 2), (1, 2))]
        seed_ratio.append(float(sum(pair) / 3 / g.diagonal().mean().sqrt().clamp_min(1e-30)))
    g0 = sum(gram([f[k] for f in by_seed[0]], scales[k], runtime.device) for k in scales)
    across = gram_stats(g0, labels)
    result = {
        "seed_spread_rel_mean": sum(seed_ratio) / len(seed_ratio),
        "seed_spread_rel_per_row": seed_ratio,
        "across_prompt_rho": across["rho"],
        "across_prompt_rms_dev_over_row_norm": across["rms_dev"] / max(across["norm_row_mean"], 1e-30),
        "tau": {},
    }
    for name, seed, steps in (("seed0", 0, None), ("seed1", 1, None), ("seed2", 2, None),
                              ("K1", 0, 1), ("K2", 0, 2), ("K4", 0, 4)):
        factors = by_seed[seed] if steps is None else generate(seed, steps)
        _, t = tau(runtime, rows, lambda i, _ctx, f=factors: {k: (a.to(runtime.device), b.to(runtime.device))
                                                              for k, (a, b) in f[i].items()})
        result["tau"][name] = t
        print(f"[probes] denoise {name}: tau {t:.4f}", flush=True)
    bb.noise_seed, bb.eval_steps = 0, None
    result["trained_steps"] = bb.steps
    return result


# ----------------------------------------------------------------------- film
def spectrum(weight):
    """Singular values of a conv kernel as a matrix out x (in * kernel)."""
    s = torch.linalg.svdvals(weight.detach().float().reshape(weight.shape[0], -1))
    p = s**2 / (s**2).sum()
    return {"erank": float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum())), "top": s[:8].tolist(),
            "max": float(s[0]), "fro": float(s.pow(2).sum().sqrt())}


@torch.no_grad()
def probe_film(runtime, gen, rows, _args):
    conds = torch.stack([gen.condition_tokens(*gen._check(*ctx)).mean(0) for ctx in contexts(runtime, rows)])
    blocks = []
    for block in gen.backbone.blocks:
        gamma, beta = block.film(conds).float().chunk(2, dim=-1)
        entry = {}
        for name, x in (("gamma", gamma), ("beta", beta)):
            entry[name] = {
                "mean_abs": float(x.mean(0).abs().mean()),
                "across_prompt_std": float(x.std(0).mean()),
                "std_over_mean_abs": float(x.std(0).mean() / x.mean(0).abs().mean().clamp_min(1e-30)),
            }
        entry["conv"] = spectrum(block.conv.weight)
        blocks.append(entry)
    return {"blocks": blocks}


# ------------------------------------------------------------------ hyperconv
@torch.no_grad()
def probe_hyperconv(runtime, gen, rows, args):
    bb = gen.backbone
    norms: dict[str, list[float]] = {}
    hooks = []
    stages = [(f"ramp{i}", m) for i, m in enumerate(bb.ramp)] + [
        (f"block{i}", m) for i, m in enumerate(bb.blocks) if i % 5 == 0 or i == len(bb.blocks) - 1
    ]
    for name, module in stages:
        hooks.append(module.register_forward_hook(
            lambda _m, _i, out, name=name: norms.setdefault(name, []).append(float(out.float().pow(2).mean().sqrt()))
        ))
    _, base_tau = tau(runtime, rows, lambda _i, ctx: gen(*ctx))
    for h in hooks:
        h.remove()
    result = {"activation_rms": {k: sum(v) / len(v) for k, v in norms.items()}, "tau_own": base_tau, "zeroed": {}}
    original = gen.condition_image
    labels = [f"layer{i}" for i in range(gen.condition_layers)] + ["length"]
    for channel, label in enumerate(labels):
        def masked(summaries, lengths, channel=channel):
            image = original(summaries, lengths).clone()
            image[channel] = 0
            return image
        gen.condition_image = masked
        try:
            _, t = tau(runtime, rows, lambda _i, ctx: gen(*ctx))
        finally:
            gen.condition_image = original
        result["zeroed"][label] = {"tau": t, "delta": t - base_tau}
        print(f"[probes] hyperconv zero {label}: delta tau {t - base_tau:+.4f}", flush=True)
    return result


# ------------------------------------------------------------------------ mlp
@torch.no_grad()
def probe_mlp(runtime, gen, rows, _args):
    hidden = []
    for ctx in contexts(runtime, rows):
        hidden.append(gen._backbone([gen._check(*ctx)], [ctx])[0].float())  # [T, d]
    h = torch.stack(hidden)  # [n, T, d]
    mean = h.mean(0)
    var = (h - mean).pow(2).sum(-1).mean(0)  # per token, across prompts
    rel = var / mean.pow(2).sum(-1).clamp_min(1e-30)
    keys = key_groups(gen).to(h.device)
    n_keys = len(gen.token_keys)
    per_key = torch.zeros(n_keys, device=h.device).index_add_(0, keys, rel) / gen.rank
    return {
        "keys": gen.token_keys,
        "rel_var_per_key": per_key.tolist(),
        "rel_var_per_rank": rel.view(n_keys, gen.rank).mean(0).tolist(),
        "rel_var_mean": float(rel.mean()),
    }


def analyse(runtime, job, output, gen, args):
    started = time.time()
    if not hasattr(gen, "backbone_name") or gen.backbone_name not in PROBES[args.probe]:
        raise ValueError(f"Probe {args.probe} needs one of {PROBES[args.probe]}")
    rows = rows_per_category(runtime, job, args.per_category)
    fn = {"attention": probe_attention, "denoise": probe_denoise, "film": probe_film,
          "hyperconv": probe_hyperconv, "mlp": probe_mlp}[args.probe]
    result = fn(runtime, gen, rows, args)
    result.update({"probe": args.probe, "backbone": gen.backbone_name, "run": str(output), "rows": len(rows),
                   "seconds": time.time() - started})
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe")
    p.add_argument("--tier", required=True)
    p.add_argument("probe", choices=tuple(PROBES))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--per-category", type=int, default=100)
    args = p.parse_args(argv)
    result = C.with_trained(args.recipe, args.tier, lambda *a: analyse(*a, args), snapshot=args.snapshot)
    C.write_json(args.out, result)
    print(f"[probes] {args.probe} done ({result['seconds']:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
