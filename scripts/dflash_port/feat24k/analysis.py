"""LHTRAIN Track B (FEAT24K, 2026-12-04): B1 (target mean pool) and B2 (UltraBERT-150M) against the NEWMIX 24K arms.

    .venv/bin/python scripts/dflash_port/feat24k/analysis.py [--resamples 5000]

Same metrics and helpers as scripts/dflash_port/newmix/analysis.py (τ = accepted length per 16-token block incl. the
bonus token; acceptance rate = (τ − 1) / 15; "all" = macro over the 6 domains, OOD: over benchmarks; Δ with 95 % CI
from a paired bootstrap stratified by category). Arms: base drafter, static r64, B0 (big generator r64, last prompt
token, the existing run), AMB r64 (context), B1, B2. Splits: validation, test, OOD v4. Also the training-validation
history of each generator. Missing runs are listed and skipped.
Writes output/dflash-lora/feat24k/analysis/analysis.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/dflash_port/newmix"))
sys.path.insert(0, str(ROOT / "scripts/dflash_port"))
import analysis as nm  # noqa: E402  (scripts/dflash_port/newmix/analysis.py)

RUNS = Path("/workspace/yusuf/runs/dflash/newmix24k")
OUT = ROOT / "output/dflash-lora/feat24k/analysis"
ARMS = {  # label: (run dir, base stage?)
    "base": (RUNS / "newmix24k-static-lora-attn-r64-3ep-kl", True),
    "static r64": (RUNS / "newmix24k-static-lora-attn-r64-3ep-kl", False),
    "B0 generator (last token)": (RUNS / "newmix24k-generator-attn-r64-3ep-kl-pt256", False),
    "AMB r64": (RUNS / "newmix24k-amb-attn-r64-3ep-kl-pt256", False),
    "B1 generator (target mean pool)": (RUNS / "newmix24k-generator-attn-r64-3ep-kl-pt256-tmean", False),
    "B2 generator (UltraBERT-150M)": (RUNS / "newmix24k-generator-attn-r64-3ep-kl-pt256-ub150", False),
}
PAIRS = [
    ("B1 generator (target mean pool)", "B0 generator (last token)"),
    ("B2 generator (UltraBERT-150M)", "B0 generator (last token)"),
    ("B1 generator (target mean pool)", "B2 generator (UltraBERT-150M)"),
    ("B1 generator (target mean pool)", "static r64"),
    ("B2 generator (UltraBERT-150M)", "static r64"),
    ("B0 generator (last token)", "static r64"),
    ("B1 generator (target mean pool)", "AMB r64"),
    ("B2 generator (UltraBERT-150M)", "AMB r64"),
    ("static r64", "base"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resamples", type=int, default=5000)
    args = ap.parse_args()
    out = {"arms": {}, "pairs": {}, "history": {}, "missing": []}
    rows = {}
    for split in nm.SPLITS:
        for label, (run, base) in ARMS.items():
            r = nm.rows_for(run, split, "newmix24k", base=base)
            if r is None:
                out["missing"].append(f"{label}/{split}")
                continue
            rows[(label, split)] = r
            out["arms"].setdefault(label, {})[split] = nm.scores(r)[0]
        for arm, ref in PAIRS:
            if (arm, split) in rows and (ref, split) in rows:
                result = nm.paired(rows[(arm, split)], rows[(ref, split)], args.resamples)
                if result is not None:
                    out["pairs"].setdefault(f"{arm} vs {ref}", {})[split] = result
    for label, (run, base) in ARMS.items():
        if not base:
            out["history"][label] = nm.history(run)
    for name in ("tmean", "ub150"):
        run = RUNS / f"newmix24k-generator-attn-r64-3ep-kl-pt256-{name}"
        recorded = sorted(run.glob("pretraining/*/summary_features.json"))
        out.setdefault("features", {})[name] = json.loads(recorded[0].read_text()) if recorded else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for split in nm.SPLITS:
        print(f"\n## {split}")
        for label, data in out["arms"].items():
            if split in data:
                a = data[split]["all"]
                print(f"{label:34s} τ {a['tau']:.3f}  rate {a['rate']:.4f}  full_acc {a['full_acc']:.4f}")
        for pair, data in out["pairs"].items():
            if split in data:
                d = data[split]["all"]
                print(f"{pair:70s} Δτ {d['d_tau']:+.3f} [{d['ci_tau'][0]:+.3f}, {d['ci_tau'][1]:+.3f}]")
    print("missing:", out["missing"])


if __name__ == "__main__":
    main()
