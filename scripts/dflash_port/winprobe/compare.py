"""WINPROBE paired contrasts (2026-12-03; contrast list fixed before the MLP results existed).

    python compare.py [--boot 2000]

Retrieval (M5) differences between two representations on the same valid pairs: per-row top-1 hit rate (both
directions averaged), difference of means with a paired bootstrap CI over rows (stratified by domain).
Writes results/compare.csv.
"""

import argparse

import numpy as np
import pandas as pd

import analyze as A
import common as C

CONTRASTS = [
    # learning: trained vs random init (same architecture)
    ("S18-2x-mean", "S18-2x-rand-mean"), ("S18-4x-mean", "S18-4x-rand-mean"),
    ("S34-2x-mean", "S34-2x-rand-mean"), ("S34-4x-mean", "S34-4x-rand-mean"),
    ("M18-2x-mean", "M18-2x-rand-mean"), ("M34-2x-mean", "M34-2x-rand-mean"),
    # width
    ("S18-4x-mean", "S18-2x-mean"), ("S34-4x-mean", "S34-2x-mean"),
    # up-projection vs its own input layer
    ("S18-4x-mean", "T-L18-mean"), ("S34-4x-mean", "T-L34-mean"),
    ("M18-2x-mean", "T-L18-mean"), ("M34-2x-mean", "T-L34-mean"),
    # encoder input mode and size
    ("U150-ctx-L24", "U150-win-L24"), ("U380-ctx-L24", "U380-win-L24"),
    ("U380-win-L24", "U150-win-L24"), ("U380-ctx-L24", "U150-ctx-L24"),
    # families vs the generator's current input type (target aux states)
    ("U150-ctx-L24", "T-aux-mean"), ("U150-win-L24", "T-aux-mean"),
    ("S34-4x-mean", "T-aux-mean"), ("M34-2x-mean", "T-aux-mean"),
    # pooling
    ("T-aux-mean", "T-aux-last"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    ids, cats = A.probe_ids()
    win = pd.read_parquet(C.OUT / "windows.parquet")
    wk = {k: g.set_index("id") for k, g in win.groupby("key")}
    keys = C.window_keys()
    need = sorted({n for pair in CONTRASTS for n in pair})
    reps = A.load_reps(ids, ["T", "U", "S", "M"])
    hits = {}
    for name in need:
        if name not in reps:
            print(f"missing {name}")
            continue
        Z, _ = A.standardized(reps[name])
        for k in C.LENGTHS:
            for a, b in C.PAIRS:
                wa, wb = wk[f"{a}/{k}"], wk[f"{b}/{k}"]
                valid = np.array([C.pair_valid(wa.loc[i] if i in wa.index else None,
                                               wb.loc[i] if i in wb.index else None) for i in ids])
                h = np.full(len(ids), np.nan)
                h[valid] = C.retrieval_hits(Z[keys.index(f"{a}/{k}")][valid], Z[keys.index(f"{b}/{k}")][valid],
                                            cats[valid])
                hits[(name, f"{a}~{b}", k)] = h
        print(f"{name}: hits", flush=True)
    rng = np.random.default_rng(C.SEED)
    out = []
    for x, y in CONTRASTS:
        for k in C.LENGTHS:
            for a, b in C.PAIRS:
                p = f"{a}~{b}"
                if (x, p, k) not in hits or (y, p, k) not in hits:
                    continue
                hx, hy = hits[(x, p, k)], hits[(y, p, k)]
                m = ~np.isnan(hx)
                assert (m == ~np.isnan(hy)).all()
                d, yc = hx[m] - hy[m], cats[m]
                groups = [np.flatnonzero(yc == c) for c in np.unique(yc)]
                boots = np.array([d[np.concatenate([rng.choice(g, len(g)) for g in groups])].mean()
                                  for _ in range(args.boot)])
                out.append({"a": x, "b": y, "pair": p, "k": k, "n": int(m.sum()), "top1_a": hx[m].mean(),
                            "top1_b": hy[m].mean(), "diff": d.mean(), "lo": np.quantile(boots, .025),
                            "hi": np.quantile(boots, .975)})
    df = pd.DataFrame(out)
    df.to_csv(A.RES / "compare.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
