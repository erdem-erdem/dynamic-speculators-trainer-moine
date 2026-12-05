"""LHTRAIN Track A analysis (2026-12-04): τ by answer position for every arm × refresh period P, on thinking test + OOD v4.

    .venv/bin/python scripts/dflash_port/lhtrain/analysis.py [--resamples 2000] [--mode recompute]

Input: `refresh_eval.py` outputs under output/dflash-lora/lhtrain/eval/<arm>/<split>/P<P>_<mode>/rows.json (run
`refresh_eval.py merge` first). Missing cells are listed and skipped, so this runs while arms are still training.

Metrics (longhorizon PLAN §4, lhtrain PLAN §3):
    τ          teacher-forced accepted length per 16-token block incl. the bonus token, anchors every 16th answer
               position. "pooled" = block-weighted over all rows (the harness's number); "macro" = mean over
               categories of the per-category pooled τ.
    τ(t)       pooled τ per 1,024-token answer-position bin.
    AUG(T)     (1/T) ∫₀ᵀ (τ_arm(t) − τ_base(t)) dt = mean over the bins below T of the gain over the base drafter
               (bins without blocks are skipped). T = 4K / 8K / 16K / 32K.
    fixed-row  the same, only on rows whose answer is at least T long (same rows in every bin: no survivorship).
    controls   stale (K/V kept across refreshes, P = 1024); once (one refresh at c = P, held); xrow (adapters from
               the previous row's conditions). See refresh_eval.py.
    Δ          paired difference between two cells (identical rows), 95 % CI from a bootstrap over rows stratified by
               category; for AUG the base terms cancel, so Δ AUG = mean over bins of τ_a(t) − τ_b(t).
Writes output/dflash-lora/lhtrain/analysis/analysis.json and prints the main tables.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "output/dflash-lora/lhtrain/eval"
OUT = ROOT / "output/dflash-lora/lhtrain/analysis"
BIN = 1024
NBINS = 40  # 40,960 tokens
HORIZONS = (4096, 8192, 16384, 32768)
PERIODS = (0, 256, 512, 1024, 2048)
SPLITS = ("test", "ood")
# name: (eval dir, periods evaluated)
ARMS = {
    "base": ("base", (0,)),
    "static102k": ("static102k", (0,)),
    "amb102k": ("amb102k", PERIODS),
    "A1 AMB window": ("a1_amb_window", PERIODS),
    "A2 static": ("a2_static", (0,)),
    "A3 AMB last": ("a3_amb_last", PERIODS),
    "A4 big window": ("a4_big_window", PERIODS),
    "A5 big last": ("a5_big_last", PERIODS),
}
GENERATORS = ("A1 AMB window", "A3 AMB last", "A4 big window", "A5 big last")
# controls on generator arms: stale K/V at P = 1024; source controls (refresh_eval --source, eval_sources.sh)
SOURCE_CELLS = (("stale", (1024,)), ("recompute-once", (256, 1024)), ("recompute-xrow", (0, 256)),
                ("recompute-pos", (256,)), ("recompute-cond", (256,)))


class Cell:
    """One arm × P × mode × split: per-row bin sums S, block counts N (rows × NBINS), sorted by row id."""

    def __init__(self, rows):
        rows = sorted(rows, key=lambda r: r["id"])
        self.ids = [r["id"] for r in rows]
        self.cats = np.array([r["category"] for r in rows])
        self.resp = np.array([r["resp_len"] for r in rows])
        self.S = np.zeros((len(rows), NBINS))
        self.N = np.zeros((len(rows), NBINS))
        self.SR = np.zeros(len(rows))  # reasoning part (blocks before </think>), totals only
        self.NR = np.zeros(len(rows))
        for i, r in enumerate(rows):
            for b, (s, n) in r["bins"]["all"].items():
                k = int(b) // BIN
                if k < NBINS:
                    self.S[i, k], self.N[i, k] = s, n
            for s, n in r["bins"]["reasoning"].values():
                self.SR[i] += s
                self.NR[i] += n


def load(arm_dir, split, period, mode):
    f = EVAL / arm_dir / split / f"P{period}_{mode}" / "rows.json"
    return Cell(json.loads(f.read_text())) if f.exists() else None


def strata(cell):
    return [np.flatnonzero(cell.cats == c) for c in sorted(set(cell.cats))]


def weights(cell, resamples, seed=0):
    """Bootstrap multiplicity per row (resamples × rows), stratified by category; row 0 = the observed sample."""
    rng = np.random.default_rng(seed)
    w = np.zeros((resamples + 1, len(cell.ids)))
    w[0] = 1
    for idx in strata(cell):
        draws = rng.integers(0, len(idx), size=(resamples, len(idx)))
        for j in range(len(idx)):
            np.add.at(w[1:], (np.arange(resamples), idx[draws[:, j]]), 1)
    return w


def stats(cell, w, keep=None):
    """Per resample: pooled τ, macro τ, reasoning τ, curve (resamples × NBINS)."""
    k = np.ones(len(cell.ids), bool) if keep is None else keep
    wk = w * k
    curve = (wk @ cell.S) / np.maximum(wk @ cell.N, 1e-9)
    curve[(wk @ cell.N) == 0] = np.nan
    pooled = (wk @ cell.S.sum(1)) / np.maximum(wk @ cell.N.sum(1), 1e-9)
    reasoning = (wk @ cell.SR) / np.maximum(wk @ cell.NR, 1e-9)
    per_cat = []
    for idx in strata(cell):
        m = np.zeros(len(cell.ids))
        m[idx] = 1
        per_cat.append(((wk * m) @ cell.S.sum(1)) / np.maximum((wk * m) @ cell.N.sum(1), 1e-9))
    return {"pooled": pooled, "macro": np.mean(per_cat, 0), "reasoning": reasoning, "curve": curve}


def aug(curve_a, curve_b, horizon):
    """Mean over bins below T of curve_a − curve_b (bins with blocks in both)."""
    d = (curve_a - curve_b)[..., : horizon // BIN]
    return np.nanmean(d, -1)


def ci(x):
    x = np.asarray(x)
    lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
    return {"d": float(x[0]), "ci": [float(lo), float(hi)]}


def compare(a, b, w):
    """Paired Δ (a − b): pooled, macro, reasoning, AUG(T) pooled and fixed-row."""
    if a.ids != b.ids:
        return None
    sa, sb = stats(a, w), stats(b, w)
    out = {k: ci(sa[k] - sb[k]) for k in ("pooled", "macro", "reasoning")}
    for t in HORIZONS:
        out[f"aug{t // 1024}k"] = ci(aug(sa["curve"], sb["curve"], t))
        keep = a.resp >= t
        if keep.sum() >= 10:
            fa, fb = stats(a, w, keep), stats(b, w, keep)
            out[f"aug{t // 1024}k_fixed"] = {**ci(aug(fa["curve"], fb["curve"], t)), "rows": int(keep.sum())}
    return out


def describe(cell, base):
    s = stats(cell, np.ones((1, len(cell.ids))))
    out = {"rows": len(cell.ids), "pooled": float(s["pooled"][0]), "macro": float(s["macro"][0]),
           "reasoning": float(s["reasoning"][0]),
           "curve": [None if np.isnan(v) else float(v) for v in s["curve"][0]],
           "curve_rows": [int(((cell.N[:, k]) > 0).sum()) for k in range(NBINS)]}
    if base is not None and base.ids == cell.ids:
        b = stats(base, np.ones((1, len(cell.ids))))
        for t in HORIZONS:
            out[f"aug{t // 1024}k"] = float(aug(s["curve"], b["curve"], t)[0])
            keep = cell.resp >= t
            if keep.sum() >= 10:
                one = np.ones((1, len(cell.ids)))
                out[f"aug{t // 1024}k_fixed"] = float(
                    aug(stats(cell, one, keep)["curve"], stats(base, one, keep)["curve"], t)[0])
    return out


def pairs():
    """(label a, label b) over cells named '<arm>@P<P>/<mode>'."""
    p = []
    rc = "recompute"
    for g in GENERATORS:
        for period in PERIODS:
            a = f"{g}@P{period}/{rc}"
            p += [(a, f"base@P0/{rc}"), (a, f"static102k@P0/{rc}"), (a, f"amb102k@P0/{rc}"),
                  (a, f"A2 static@P0/{rc}")]
            if period:
                p.append((a, f"{g}@P0/{rc}"))
        p.append((f"{g}@P1024/stale", f"{g}@P1024/{rc}"))
        p += [(f"{g}@P{q}/{rc}-once", f"{g}@P{q}/{rc}") for q in (256, 1024)]
        p += [(f"{g}@P{q}/{rc}-once", f"{g}@P0/{rc}") for q in (256, 1024)]
        p += [(f"{g}@P{q}/{rc}-xrow", f"{g}@P{q}/{rc}") for q in (0, 256)]
        p.append((f"{g}@P256/{rc}-xrow", f"{g}@P0/{rc}"))
        for src in ("pos", "cond"):
            p += [(f"{g}@P256/{rc}-{src}", f"{g}@P256/{rc}"), (f"{g}@P256/{rc}-{src}", f"{g}@P0/{rc}")]
    for period in PERIODS:  # condition and adapter contrasts at equal P
        p += [(f"A1 AMB window@P{period}/{rc}", f"A3 AMB last@P{period}/{rc}"),
              (f"A4 big window@P{period}/{rc}", f"A5 big last@P{period}/{rc}"),
              (f"A4 big window@P{period}/{rc}", f"A1 AMB window@P{period}/{rc}"),
              (f"A5 big last@P{period}/{rc}", f"A3 AMB last@P{period}/{rc}"),
              (f"A3 AMB last@P{period}/{rc}", f"amb102k@P{period}/{rc}")]
    p += [(f"A2 static@P0/{rc}", f"static102k@P0/{rc}"), (f"static102k@P0/{rc}", f"base@P0/{rc}"),
          (f"amb102k@P0/{rc}", f"base@P0/{rc}")]
    for period in PERIODS[1:]:
        p.append((f"amb102k@P{period}/{rc}", f"amb102k@P0/{rc}"))
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    out = {"cells": {}, "pairs": {}, "missing": [], "resamples": args.resamples, "horizons": HORIZONS, "bin": BIN}
    for split in SPLITS:
        cells = {}
        for name, (d, periods) in ARMS.items():
            for mode, mode_periods in (("recompute", periods), *SOURCE_CELLS):
                for period in mode_periods if mode == "recompute" or name in GENERATORS else ():
                    c = load(d, split, period, mode)
                    key = f"{name}@P{period}/{mode}"
                    if c is None:
                        out["missing"].append(f"{split}/{key}")
                    else:
                        cells[key] = c
        base = cells.get("base@P0/recompute")
        out["cells"][split] = {k: describe(c, base) for k, c in cells.items()}
        if not cells:
            continue
        w = weights(next(iter(cells.values())), args.resamples)
        for a, b in pairs():
            if a in cells and b in cells:
                r = compare(cells[a], cells[b], w)
                if r is not None:
                    out["pairs"].setdefault(f"{a} vs {b}", {})[split] = r
        print(f"\n## {split}: cells (pooled τ, macro τ, AUG 4K/8K/16K/32K vs base)")
        for k, v in out["cells"][split].items():
            augs = " ".join(f"{v.get(f'aug{t // 1024}k', float('nan')):+.3f}" for t in HORIZONS)
            print(f"{k:34s} {v['rows']:5d} rows  τ {v['pooled']:.3f}  macro {v['macro']:.3f}  AUG {augs}")
        print(f"\n## {split}: pairs (Δ pooled τ; Δ AUG 32K; Δ AUG 16K fixed-row)")
        for pair, data in out["pairs"].items():
            if split in data:
                r = data[split]
                f = r.get("aug16k_fixed")
                fixed = f"{f['d']:+.3f} [{f['ci'][0]:+.3f}, {f['ci'][1]:+.3f}] ({f['rows']})" if f else "-"
                print(f"{pair:66s} {r['pooled']['d']:+.3f} [{r['pooled']['ci'][0]:+.3f}, {r['pooled']['ci'][1]:+.3f}]"
                      f"  {r['aug32k']['d']:+.3f} [{r['aug32k']['ci'][0]:+.3f}, {r['aug32k']['ci'][1]:+.3f}]  {fixed}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\nmissing:", len(out["missing"]), "cells")


if __name__ == "__main__":
    main()
