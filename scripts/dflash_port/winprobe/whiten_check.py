"""WINPROBE post-hoc check (2026-12-03; decided after seeing the MLP result, not pre-registered).

    CUDA_VISIBLE_DEVICES=4 python whiten_check.py [--dims 256]

The pre-registered metrics are cosine geometry on per-dimension standardized features. A representation whose many
dimensions repeat a few input directions (e.g. the dense MLP's 8,192 units) can look collapsed in that geometry while
keeping the information. Here each main representation is PCA-whitened (fit on all its windows, top `dims`
components scaled to unit variance) before retrieval (M5) and the participation ratio. Also reports the share of
variance in the top 1 / top 10 components. Writes results/whiten.csv.
"""

import argparse

import numpy as np
import pandas as pd
import torch

import analyze as A
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, default=256)
    args = ap.parse_args()
    ids, cats = A.probe_ids()
    win = pd.read_parquet(C.OUT / "windows.parquet")
    wk = {k: g.set_index("id") for k, g in win.groupby("key")}
    keys = C.window_keys()
    reps = A.load_reps(ids, ["T", "U", "S", "M"])
    out = []
    for name in [n for n in A.MAIN if n in reps]:
        Z, _ = A.standardized(reps[name])
        allw = np.concatenate([z[~np.isnan(z).any(1)] for z in Z])
        mu = allw.mean(0)
        # exact PCA via the eigendecomposition of the window Gram matrix (n x n, n ≈ 13K) on the GPU, float64
        # (numpy SVD of [13K, 20K] did not finish one representation in 13 min on CPU)
        X = torch.from_numpy(allw - mu).to("cuda", torch.float64)
        ev, U = torch.linalg.eigh(X @ X.T)
        ev, U = ev.flip(0).clamp_min(0), U.flip(1)
        var = (ev / (len(allw) - 1)).cpu().numpy()
        Vt = (U[:, : args.dims].T @ X) / ev[: args.dims].sqrt()[:, None]  # top right singular vectors (unit norm)
        P = Vt.T.cpu().numpy() / np.sqrt(var[: args.dims])
        del X, U, Vt
        torch.cuda.empty_cache()
        share1, share10 = var[0] / var.sum(), var[:10].sum() / var.sum()
        W = [None if z is None else (z - mu) @ P for z in Z]
        for k in (1024, 2048):
            for a, b in C.PAIRS:
                wa, wb = wk[f"{a}/{k}"], wk[f"{b}/{k}"]
                valid = np.array([C.pair_valid(wa.loc[i] if i in wa.index else None,
                                               wb.loc[i] if i in wb.index else None) for i in ids])
                ja, jb = keys.index(f"{a}/{k}"), keys.index(f"{b}/{k}")
                raw = C.retrieval(Z[ja][valid], Z[jb][valid], cats[valid])
                wht = C.retrieval(W[ja][valid], W[jb][valid], cats[valid])
                out.append({"rep": name, "pair": f"{a}~{b}", "k": k, "n": raw["n"], "top1_raw": raw["top1"],
                            "top1_white": wht["top1"], "lo_white": wht["top1_ci"][0], "hi_white": wht["top1_ci"][1],
                            "var_top1": share1, "var_top10": share10})
        j = keys.index("rand1/1024")
        m = ~np.isnan(W[j]).any(1)
        out[-1]["pr_white_rand1_1024"] = C.participation_ratio(W[j][m], cats[m])
        print(f"{name}: var top1 {share1:.3f} top10 {share10:.3f}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(A.RES / "whiten.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
