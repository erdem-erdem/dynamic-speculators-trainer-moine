"""BACKBONES §7.3 dynamism and §7.4 component statistics of the generated ΔW.

    CUDA_VISIBLE_DEVICES=0 python scripts/dflash_port/backbones/dynamism.py RECIPE --tier T \
        --out output/dflash-lora/backbones/dynamism/dynamism_<arm>.json [--per-subset N] [--snapshot S]

Works for every generator (legacy LoRAGenerator, AMB core, token backbones). For the evaluated validation rows
(default all 600) it generates one LoRA per row and forms the exact Frobenius Gram matrix of ΔW_i = s·B_i·A_i per
module (no dense ΔW is materialised). From the Grams, per module, per module type, per layer and pooled:

- rho: mean over rows of ‖ΔW_i − mean ΔW‖ / ‖mean ΔW‖;
- dynamic_share: mean ‖ΔW_i − mean‖² / ‖mean‖² (across-prompt variance over the squared mean);
- norm_mean ‖mean ΔW‖, rms_dev, mean ‖ΔW_i‖;
- eta2: between-domain share of the centred variance (domain routing = high);
- erank: exp(entropy) of the normalised eigenvalues of the centred Gram (= squared singular values of the centred
  flattened ΔW matrix), k90: number of directions reaching 90 % of the variance, and the PCA spectrum (pooled).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gendiag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402


def gram_stats(g, labels, spectrum=0):
    """Statistics of one (n x n, float64) Gram matrix of flattened ΔW rows."""
    n = g.shape[0]
    h = torch.eye(n, dtype=g.dtype, device=g.device) - 1.0 / n
    centred = h @ g @ h
    dev_sq = centred.diagonal().clamp_min(0)  # ‖ΔW_i − mean‖²
    mean_sq = float(g.sum()) / n**2  # ‖mean‖²
    total = float(dev_sq.mean())
    eig = torch.linalg.eigvalsh(centred).flip(0).clamp_min(0)
    # Variance at round-off level relative to the mean (a static LoRA) counts as none.
    dynamic = float(eig.sum()) > 1e-12 * max(mean_sq * n, float(g.diagonal().sum()), 1e-300)
    p = eig / eig.sum().clamp_min(1e-300)
    nz = p[p > 0]
    erank = float(torch.exp(-(nz * nz.log()).sum())) if dynamic and len(nz) else 0.0
    k90 = int((torch.cumsum(p, 0) < 0.9).sum()) + 1 if dynamic else 0
    between = 0.0
    for c in sorted(set(labels)):
        idx = torch.tensor([i for i, x in enumerate(labels) if x == c], device=g.device)
        between += float(centred[idx][:, idx].sum()) / len(idx)
    out = {
        "norm_mean": math.sqrt(max(mean_sq, 0.0)),
        "rms_dev": math.sqrt(max(total, 0.0)),
        "norm_row_mean": float(g.diagonal().clamp_min(0).sqrt().mean()),
        "rho": float(dev_sq.sqrt().mean()) / max(math.sqrt(max(mean_sq, 0.0)), 1e-300),
        "dynamic_share": total / max(mean_sq, 1e-300),
        "eta2": between / max(n * total, 1e-300),
        "erank": erank,
        "k90": k90,
    }
    if spectrum:
        out["explained"] = torch.cumsum(p, 0)[:spectrum].tolist()
    return out


@torch.no_grad()
def collect(generator, runtime, rows, batch=18):
    """Per-row factors on CPU (float32), batched through forward_cohorts."""
    from speculators.generator.offline_eval import host_factors  # noqa: PLC0415

    factors, shared = [], {}
    for start in range(0, len(rows), batch):
        contexts = [runtime.corpus.context([r], "last", runtime.device) for _, r in rows[start:start + batch]]
        out = generator.forward_cohorts(contexts)
        for i in range(len(contexts)):
            # Shared A (AMB core) kept once on the host (amb_rank 2026-12-01).
            factors.append(host_factors({k: (a[i].float(), b[i].float()) for k, (a, b) in out.items()}, shared, generator))
    return factors


def analyse_factors(factors, labels, scales, layout, device, spectrum=32):
    from speculators.generator.offline_eval import gram  # noqa: PLC0415

    grams = {k: gram([f[k] for f in factors], scales[k], device) for k in factors[0]}
    result = {"modules": {k: gram_stats(g, labels) for k, g in grams.items()}}
    for kind, index in (("types", 0), ("layers", 1)):
        groups: dict[str, list] = {}
        for k in grams:
            groups.setdefault(str(layout[k][index]), []).append(grams[k])
        result[kind] = {name: gram_stats(sum(gs), labels) for name, gs in groups.items()}
    result["pooled"] = gram_stats(sum(grams.values()), labels, spectrum=spectrum)
    return result


def first_per_subset(rows, count):
    seen: dict[str, int] = {}
    kept = []
    for subset, row in rows:
        if seen.get(subset, 0) < count:
            kept.append((subset, row))
            seen[subset] = seen.get(subset, 0) + 1
    return kept


def layout_of(generator, runtime):
    layout = getattr(generator, "layout", None)
    return layout if layout else {k: (k, 0) for k in runtime.paths}


def analyse(runtime, job, output, generator, args):
    started = time.time()
    rows = C.eval_rows(runtime, job, "val")
    if args.per_subset:
        rows = first_per_subset(rows, args.per_subset)
    labels = [C.category(s) for s, _ in rows]
    t0 = time.time()
    factors = collect(generator, runtime, rows)
    if runtime.device.type == "cuda":
        torch.cuda.synchronize()
    gen_ms = 1000 * (time.time() - t0) / len(rows)
    result = analyse_factors(factors, labels, C.scales(runtime), layout_of(generator, runtime), runtime.device)
    result.update({
        "run": str(output), "rows": len(rows), "labels": sorted(set(labels)),
        "snapshot": str(args.snapshot) if args.snapshot else None,
        "generation_ms_per_prompt": gen_ms,
        "parameter_counts": generator.parameter_counts() if hasattr(generator, "parameter_counts") else
        {"total": sum(p.numel() for p in generator.parameters())},
        "seconds": time.time() - started,
    })
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe")
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--per-subset", type=int, help="first N validation rows per subset (default all)")
    args = p.parse_args(argv)
    result = C.with_trained(args.recipe, args.tier, lambda *a: analyse(*a, args), snapshot=args.snapshot)
    C.write_json(args.out, result)
    pooled = result["pooled"]
    print(f"[dynamism] {result['rows']} rows: rho {pooled['rho']:.4f} share {pooled['dynamic_share']:.4g} "
          f"eta2 {pooled['eta2']:.3f} erank {pooled['erank']:.2f} k90 {pooled['k90']} -> {args.out}")


if __name__ == "__main__":
    main()
