"""BACKBONES §7.4 module knockouts: which module type's prompt-specific ΔW matters?

    CUDA_VISIBLE_DEVICES=0 python scripts/dflash_port/backbones/knockouts.py RECIPE --tier T \
        --out output/dflash-lora/backbones/knockouts/knockouts_<arm>.json [--per-subset N]

For every evaluated validation row (default all 600) and module type t in {q, k, v, o}:

  own        the row's own generated LoRA, all modules (low rank, as in training validation)
  mean:t     type t's ΔW replaced by its mean over the evaluated rows (dense, exact: A = I, B = ΔW / s); others own
  static:t   type t replaced by the prompt-free factors (`prompt_free_factors`: the static path of a token
             generator, the head biases of a legacy generator); others own
  mean:all   every module's ΔW replaced by the mean ΔW ("one average patch")

A drop of mean:t below own means the per-prompt variation of type t helps; static:t below mean:t means the
prompt-independent part learned in the generator's weights matters beyond the static path. Reported: τ and
full-block acceptance per variant and paired bootstrap Δ vs own (stratified by subset).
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
from dynamism import collect, first_per_subset, layout_of  # noqa: E402


def module_types(layout):
    return list(dict.fromkeys(t for t, _ in layout.values()))


def mean_dense(factors, scale, device):
    """Mean ΔW per key over rows (float32, on device)."""
    keys = list(factors[0])
    mean = {}
    for k in keys:
        acc = None
        for f in factors:
            dw = scale[k] * (f[k][1].to(device).float() @ f[k][0].to(device).float())
            acc = dw if acc is None else acc.add_(dw)
        mean[k] = acc / len(factors)
    return mean


def dense_pair(dw, scale):
    """Exact dense factors for ΔW: A = I (in x in), B = ΔW / s, so s * B @ A = ΔW."""
    eye = torch.eye(dw.shape[1], device=dw.device, dtype=dw.dtype)
    return eye, dw / scale


def variant_factors(own, keys_of_type, replace):
    """`own` with the keys of one type replaced by `replace[key]` (factor pairs)."""
    return {k: (replace[k] if k in keys_of_type else v) for k, v in own.items()}


def analyse(runtime, job, output, generator, args):
    started = time.time()
    dev = runtime.device
    rows = C.eval_rows(runtime, job, "val")
    if args.per_subset:
        rows = first_per_subset(rows, args.per_subset)
    scale = C.scales(runtime)
    layout = layout_of(generator, runtime)
    types = module_types(layout)
    by_type = {t: {k for k, (tt, _) in layout.items() if tt == t} for t in types}
    factors = collect(generator, runtime, rows)
    mean = mean_dense(factors, scale, dev)
    mean_pairs = {k: dense_pair(v, scale[k]) for k, v in mean.items()}
    static = {k: (a.detach().float().to(dev), b.detach().float().to(dev))
              for k, (a, b) in generator.prompt_free_factors().items()}
    variants = ["own", "mean:all", *[f"mean:{t}" for t in types], *[f"static:{t}" for t in types]]
    records = {v: [] for v in variants}
    for i, (_, row) in enumerate(rows):
        own = {k: (a.to(dev), b.to(dev)) for k, (a, b) in factors[i].items()}
        for v in variants:
            if v == "own":
                f = own
            elif v == "mean:all":
                f = mean_pairs
            else:
                kind, t = v.split(":")
                f = variant_factors(own, by_type[t], mean_pairs if kind == "mean" else static)
            records[v].append(C.row_counts(runtime, row, f))
        if (i + 1) % 100 == 0:
            print(f"[knockouts] {i + 1}/{len(rows)} rows ({time.time() - started:.0f}s)", flush=True)
    summary = {}
    for v in variants:
        tau, cats = C.headline(records[v], rows, "eal")
        acc, _ = C.headline(records[v], rows, "full_acc")
        entry = {"tau": tau, "full_acc": acc, "tau_categories": cats}
        if v != "own":
            entry["vs_own"] = C.paired_delta(records["own"], records[v], rows)
        summary[v] = entry
    return {"run": str(output), "rows": [[s, r] for s, r in rows], "module_types": types, "summary": summary,
            "records": records, "seconds": time.time() - started}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe")
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--per-subset", type=int)
    args = p.parse_args(argv)
    result = C.with_trained(args.recipe, args.tier, lambda *a: analyse(*a, args), snapshot=args.snapshot)
    C.write_json(args.out, result)
    s = result["summary"]
    print(f"[knockouts] own τ {s['own']['tau']:.4f}; " + "; ".join(
        f"{k} {v['vs_own']['delta']:+.4f}" for k, v in s.items() if "vs_own" in v))


if __name__ == "__main__":
    main()
