"""Post-hoc training-dynamics measurements (the "Where the learning went" protocol), from a trained checkpoint.

    CUDA_VISIBLE_DEVICES=0 python scripts/dflash_port/backbones/posthoc_dynamics.py RECIPE --tier T \
        --out output/dflash-lora/backbones/posthoc/posthoc_<arm>.json [--train-per-domain 15] [--steps 16]

Everything is recomputed from the final checkpoint and the exactly reconstructed initial generator
(`runtime.new_generator` seeds with cfg.seed before construction, as training does):

1. Prompt dependence ρ per projection: ρ = mean_i ‖ΔW_i − ΔW̄‖² / ‖ΔW̄‖² (600 validation rows, one LoRA per row; exact
   Gram matrices, no dense ΔW).
2. Capacity: participation ratio PR = (Σλ)² / Σλ² of the centred Gram, per projection and pooled; directions available =
   min(rows − 1, design limit); utilisation = PR / available.
3. Prompt information: increase of the training objective (KL + D-PACE, train-mode anchors fixed per row) on validation rows when the LoRA is built from a same-domain prompt, an other-domain
   prompt, or the null condition (zero summary, length 1); plus condition geometry: PR of the centred condition vectors
   and leave-one-out nearest-centroid domain accuracy.
4. Which part lowered the loss: path-integral attribution of the training objective L(θ_final) − L(θ_init) on training rows along the straight
   path θ(s) = θ_init + s·(θ_final − θ_init): Δ_g = Σ_k w_k ∇_g L(θ(s_k)) · (θ_final − θ_init)_g (midpoint rule). The
   per-group terms sum to the total change (residual reported). This is NOT loss-change allocation along the training
   trajectory (which needs per-update logging); it splits the same total change along the straight path.
5. Is the reading side starved: per group, the size of the final AdamW update from the saved moments,
   ‖lr·(m̂/(√v̂+ε) + wd·θ)‖ / ‖θ‖, and the total movement ‖θ_final − θ_init‖ / ‖θ_final‖; ratios reading / writing.

Groups (by role): reading = turns the prompt into a condition; trunk = decoder / backbone body; writing = the layer that
writes the adapter (head or unembedding weights); static = parts equal for every prompt (head biases, per-key biases,
the AMB A/B masters, the token arms' A0/B0).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gendiag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from dynamism import collect  # noqa: E402

LEGACY_ROLE = (
    ("reading", r"^(encoder|condition)\."),
    ("trunk", r"^(decoder|module_embedding|layer_embedding)\."),
    ("writing", r"^heads\..*\.(A|B|M)\.weight$"),
    ("static", r"^(heads\..*\.(A|B|M)\.bias|biases\.|core_a\.|core_b\.)"),
)
TOKEN_ROLE = {"reader": "reading", "backbone": "trunk", "unembed": "writing", "static": "static"}
ROLES = ("reading", "trunk", "writing", "static")


def roles(gen):
    if hasattr(gen, "diagnostic_groups"):
        return {n: TOKEN_ROLE[g] for n, g in gen.diagnostic_groups().items()}
    out = {}
    for n, _ in gen.named_parameters():
        out[n] = next((r for r, p in LEGACY_ROLE if re.search(p, n)), None)
        if out[n] is None:
            raise ValueError(f"No role for {n}")
    return out


def design_limit(gen):
    """Max number of independent directions of ΔW across prompts allowed by the design (per key)."""
    if getattr(gen, "core", False):  # AMB: ΔW linear in M(x) = head(decoded 256-wide vector)
        return gen.decoder[0].out_features
    return math.inf  # B(x)·A(x) (legacy factors) or (B0 + ΔB)(A0 + ΔA) (token arms): bilinear, unbounded here


def pr_of(eig):
    eig = eig.clamp_min(0)
    s = float(eig.sum())
    return 0.0 if s <= 0 else s**2 / float(eig.pow(2).sum())


def centred_eig(g):
    n = g.shape[0]
    h = torch.eye(n, dtype=g.dtype, device=g.device) - 1.0 / n
    return torch.linalg.eigvalsh(h @ g @ h)


def rho_sq(g):
    n = g.shape[0]
    h = torch.eye(n, dtype=g.dtype, device=g.device) - 1.0 / n
    dev = (h @ g @ h).diagonal().clamp_min(0).mean()
    mean_sq = g.sum() / n**2
    return float(dev / mean_sq.clamp_min(1e-300))


@torch.no_grad()
def condition_vectors(gen, runtime, rows):
    out = []
    for _, r in rows:
        ctx = runtime.corpus.context([r], "last", runtime.device)
        if hasattr(gen, "diagnostic_groups"):
            checked = gen._check(*ctx)
            if gen.backbone_name == "hyperconv":
                x = gen.condition_image(*checked)[None]
                for block in gen.backbone.ramp:
                    x = block(x)
                v = x.float().mean((-2, -1))[0]  # channel means after the reading ramp
            else:
                v = gen.condition_tokens(*checked).float().reshape(-1)
        else:
            v = gen.condition(gen.pool_examples(gen.encode_examples(*ctx))).float()
        out.append(v)
    return torch.stack(out)


def geometry(x, labels):
    x = x - x.mean(0)
    cov_eig = torch.linalg.eigvalsh((x @ x.T).double())
    acc, cats = 0, sorted(set(labels))
    idx = {c: [i for i, l in enumerate(labels) if l == c] for c in cats}
    sums = {c: x[idx[c]].sum(0) for c in cats}
    for i, l in enumerate(labels):  # leave-one-out nearest centroid
        best, bd = None, None
        for c in cats:
            k = len(idx[c]) - (c == l)
            cen = (sums[c] - (x[i] if c == l else 0)) / k
            d = float((x[i] - cen).pow(2).sum())
            if bd is None or d < bd:
                best, bd = c, d
        acc += best == l
    return {"dim": x.shape[1], "pr": pr_of(cov_eig), "centroid_accuracy": acc / len(labels), "chance": 1 / len(cats)}


OBJECTIVE_SEED = 20261128


def objective(runtime, row, factors, *, grad=False):
    """The training objective (KL + D-PACE) of one row: drafter in train mode (as in training), random anchors fixed by
    a per-row seed so every variant sees the same anchors and the same training noise. The evaluation-mode
    "loss" metric is not this objective (it rises during training while τ improves), so it is not used here."""
    runtime.drafter.train()
    total, tokens = 0.0, 0
    try:
        # One seed per row before the batches are built: the training noise on the hidden states and the random
        # anchors are then identical for every variant of the same row.
        torch.manual_seed(OBJECTIVE_SEED + int(row))
        for batch, _ in runtime.corpus.microbatches([row], runtime.device, runtime.dtype, training=True):
            with torch.set_grad_enabled(grad):
                _, loss, _ = runtime.forward(batch, factors)
            n = int(batch["loss_mask"].sum())
            if grad:
                (loss * n).backward()
            total += float(loss) * n
            tokens += n
    finally:
        runtime.drafter.eval()
    return total / tokens, tokens


def row_loss(runtime, row, factors):
    return objective(runtime, row, factors)


def swap_gaps(gen, runtime, rows, factors):
    import controls  # noqa: PLC0415

    same, cross = controls.donors(rows)
    dev = runtime.device
    null_ctx = None
    out = {"own": [], "same": [], "cross": [], "null": []}
    for i, (_, r) in enumerate(rows):
        own = {k: (a.to(dev), b.to(dev)) for k, (a, b) in factors[i].items()}
        if null_ctx is None:
            s, n = runtime.corpus.context([r], "last", dev)
            null_ctx = (torch.zeros_like(s), torch.ones_like(n))
            with torch.no_grad():
                null = {k: (a.float(), b.float()) for k, (a, b) in gen(*null_ctx).items()}
        for name, f in (("own", own), ("same", factors[same[i]]), ("cross", factors[cross[i]]), ("null", null)):
            f = {k: (a.to(dev), b.to(dev)) for k, (a, b) in f.items()}
            out[name].append(row_loss(runtime, r, f)[0])
    mean = {k: sum(v) / len(v) for k, v in out.items()}
    return {"loss_own": mean["own"], **{f"gap_{k}": mean[k] - mean["own"] for k in ("same", "cross", "null")}}


def loss_on(gen, runtime, rows, *, grad):
    """Token-weighted mean training loss of `rows` (one LoRA per row, eval anchors); backprop if grad."""
    total_tokens = 0
    total = 0.0
    from speculators.generator.model import backward_factors, detached_factors  # noqa: PLC0415

    for start in range(0, len(rows), 18):
        chunk = rows[start:start + 18]
        contexts = [runtime.corpus.context([r], "last", runtime.device) for _, r in chunk]
        with torch.set_grad_enabled(grad):
            generated = gen.forward_cohorts(contexts)
        leaves = detached_factors(generated) if grad else generated
        for j, (_, r) in enumerate(chunk):
            lf = {k: (a[j], b[j]) for k, (a, b) in leaves.items()}
            value, tokens = objective(runtime, r, lf, grad=grad)
            total += value * tokens
            total_tokens += tokens
        if grad:
            backward_factors(generated, leaves)
    return total / total_tokens, total_tokens


def tau_on(gen, runtime, rows):
    """Macro τ over domains (as the headline metric) of `rows`, one LoRA per row (eval mode, validation anchors)."""
    records = []
    for start in range(0, len(rows), 18):
        chunk = rows[start:start + 18]
        with torch.no_grad():
            out = gen.forward_cohorts([runtime.corpus.context([r], "last", runtime.device) for _, r in chunk])
        for j, (_, r) in enumerate(chunk):
            records.append(C.row_counts(runtime, r, {k: (a[j], b[j]) for k, (a, b) in out.items()}))
    return C.headline(records, rows, "eal")[0]


def shapley_attribution(gen, init_state, runtime, rows, metric):
    """Exact Shapley split of L(final) − L(init) over the 4 role groups: the loss is evaluated with every subset of
    groups at their final weights and the rest at their initial weights (16 evaluations); each group's value is its
    average marginal effect over all orders. The values add up to the total change exactly."""
    from itertools import combinations  # noqa: PLC0415

    params = dict(gen.named_parameters())
    role = roles(gen)
    present = [r for r in ROLES if any(role[n] == r for n in params)]
    final = {n: p.detach().clone() for n, p in params.items()}
    init = {n: init_state[n].to(final[n].device, final[n].dtype) for n in params}
    cache = {}

    def value(subset):
        key = frozenset(subset)
        if key not in cache:
            with torch.no_grad():
                for n, p in params.items():
                    p.data = (final if role[n] in key else init)[n].clone()
            cache[key] = metric(gen, runtime, rows)
        return cache[key]

    n = len(present)
    shap = {r: 0.0 for r in present}
    for r in present:
        others = [x for x in present if x != r]
        for k in range(n):
            for sub in combinations(others, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                shap[r] += w * (value(set(sub) | {r}) - value(set(sub)))
    with torch.no_grad():
        for name, p in params.items():
            p.data = final[name]
    l0, l1 = value(set()), value(set(present))
    change = l1 - l0
    singles = {r: value({r}) - l0 for r in present}  # switching on one group alone
    return {"method": "shapley over role groups", "init": l0, "final": l1, "change": change,
            "attribution": shap, "share_of_drop": {r: (v / change if change else None) for r, v in shap.items()},
            "alone": singles, "residual": change - sum(shap.values()), "rows": len(rows),
            "subsets": {"+".join(sorted(k)) or "none": v for k, v in cache.items()}}


def movement(gen, init_state, checkpoint, cfg):
    params = list(gen.named_parameters())
    role = roles(gen)
    opt = checkpoint["optimizer"]
    group = opt["param_groups"][0]
    lr, wd, eps = group["lr"], group.get("weight_decay", cfg.optimization.weight_decay), group.get("eps", 1e-8)
    beta1, beta2 = group.get("betas", (0.9, 0.999))
    acc = {r: {"step_sq": 0.0, "theta_sq": 0.0, "move_sq": 0.0, "numel": 0} for r in ROLES}
    for i, (n, p) in enumerate(params):
        st = opt["state"].get(i)
        theta = p.detach().float().cpu()
        a = acc[role[n]]
        a["theta_sq"] += float(theta.pow(2).sum())
        a["move_sq"] += float((theta - init_state[n].float().cpu()).pow(2).sum())
        a["numel"] += theta.numel()
        if st:
            t = float(st["step"])
            m = st["exp_avg"].float() / (1 - beta1**t)
            v = st["exp_avg_sq"].float() / (1 - beta2**t)
            step = lr * (m / (v.sqrt() + eps) + wd * theta)
            a["step_sq"] += float(step.pow(2).sum())
    out = {r: {"update_ratio": (a["step_sq"] / a["theta_sq"]) ** 0.5 if a["theta_sq"] else None,
               "moved_ratio": (a["move_sq"] / a["theta_sq"]) ** 0.5 if a["theta_sq"] else None,
               "numel": a["numel"]} for r, a in acc.items() if a["numel"]}
    w = out.get("writing", {})
    for key in ("update_ratio", "moved_ratio"):
        if out.get("reading", {}).get(key) and w.get(key):
            out[f"reading_over_writing_{key}"] = out["reading"][key] / w[key]
    out["lr_final"] = lr
    return out


def analyse(runtime, job, output, gen, args):
    started = time.time()
    rows = C.eval_rows(runtime, job, "val")
    labels = [C.category(s) for s, _ in rows]
    scales = C.scales(runtime)
    layout = getattr(gen, "layout", None) or {k: (k, 0) for k in scales}
    # Exact initial generator (same seed and construction as training), on CPU copy.
    init_gen = runtime.new_generator("last")
    init_state = {n: p.detach().cpu().clone() for n, p in init_gen.named_parameters()}
    del init_gen
    torch.cuda.empty_cache()
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    from speculators.generator.offline_eval import gram  # noqa: PLC0415

    gen.eval()
    factors = collect(gen, runtime, rows)
    types = list(dict.fromkeys(t for t, _ in layout.values()))
    grams = {k: gram([f[k] for f in factors], scales[k], runtime.device) for k in factors[0]}
    limit = design_limit(gen)
    available = min(len(rows) - 1, limit)
    per_type = {}
    for t in types:
        g = sum(grams[k] for k in grams if layout[k][0] == t)
        per_type[t] = {"rho": rho_sq(g), "pr": pr_of(centred_eig(g))}
    pooled = sum(grams.values())
    capacity = {"available": available, "design_limit": None if math.isinf(limit) else limit,
                "pr_pooled": pr_of(centred_eig(pooled)), "per_type": per_type}
    capacity["utilisation_pooled"] = capacity["pr_pooled"] / available
    print(f"[posthoc] ρ/capacity done ({time.time() - started:.0f}s)", flush=True)
    info = swap_gaps(gen, runtime, rows, factors)
    info["condition"] = geometry(condition_vectors(gen, runtime, rows), labels)
    print(f"[posthoc] swap gaps + condition done ({time.time() - started:.0f}s)", flush=True)
    import random  # noqa: PLC0415

    train = C.eval_rows(runtime, job, "train", per_category=args.train_per_domain, seed=7)
    random.Random(0).shuffle(train)
    val120 = [x for c in sorted(set(labels)) for x in [rw for rw, lb in zip(rows, labels) if lb == c][:20]]
    loss = {
        "tau_validation": shapley_attribution(gen, init_state, runtime, val120, tau_on),
        "objective_train": shapley_attribution(
            gen, init_state, runtime, train, lambda g, rt, rw: loss_on(g, rt, rw, grad=False)[0]),
    }
    print(f"[posthoc] attribution done ({time.time() - started:.0f}s): τ {loss['tau_validation']['attribution']} "
          f"objective {loss['objective_train']['attribution']}", flush=True)
    move = movement(gen, init_state, checkpoint, runtime.cfg)
    return {"run": str(output), "rows": len(rows), "rho_capacity": capacity, "prompt_info": info,
            "loss_attribution": loss, "movement": move, "seconds": time.time() - started}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe")
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--train-per-domain", type=int, default=10)
    p.add_argument("--steps", type=int, default=12)
    args = p.parse_args(argv)
    result = C.with_trained(args.recipe, args.tier, lambda *a: analyse(*a, args))
    C.write_json(args.out, result)
    print(f"[posthoc] done ({result['seconds']:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
