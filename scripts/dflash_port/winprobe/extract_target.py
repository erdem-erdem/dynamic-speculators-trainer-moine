"""WINPROBE stage 1 (2026-12-03): target (Qwen3-8B) window features.

    CUDA_VISIBLE_DEVICES=4 python extract_target.py --shard 0 --nshards 4

One forward over prompt + answer per probe row, with `longhorizon/drift.py:target_states` (decoder-layer outputs
2/10/18/26/34/36; checked against the vLLM store: cos >= 0.9997). Every window of `windows.parquet` is pooled by
mean and last token. Writes feats/target_shard{I}.npz: ids [n], keys [K], x [n, K, 6 layers, 2 pools, 4096] float32
(NaN where a window does not exist).
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

import common as C

sys.path.insert(0, str(C.ROOT / "scripts/dflash_port/longhorizon"))
from drift import load_target, target_states  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    args = ap.parse_args()
    out = C.OUT / "feats" / f"target_shard{args.shard}.npz"
    if out.exists():
        print("done already")
        return
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    rows = rows[rows.split == "probe"].sort_values("id").reset_index(drop=True).iloc[args.shard::args.nshards]
    win = pd.read_parquet(C.OUT / "windows.parquet")
    keys = C.window_keys()
    x = np.full((len(rows), len(keys), len(C.TARGET_LAYERS), 2, 4096), np.nan, np.float32)
    model = load_target("cuda")
    t0 = time.time()
    for n, r in enumerate(rows.itertuples(index=False)):
        ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
        st = target_states(model, ids, "cuda")  # [T, 6, 4096]
        w = win[win.id == r.id].set_index("key")
        present = [k for k in keys if k in w.index]
        spans = [(int(w.loc[k, "start"]), int(w.loc[k, "end"])) for k in present]
        mean, last = C.pool_windows(st, r.prompt_tokens, spans)
        for j, k in enumerate(present):
            x[n, keys.index(k), :, 0] = mean[j].cpu().numpy()
            x[n, keys.index(k), :, 1] = last[j].cpu().numpy()
        del st
        if (n + 1) % 20 == 0:
            print(f"shard {args.shard}: {n + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    if np.isinf(x).any():
        raise RuntimeError("infinite features")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=rows.id.to_numpy(), keys=np.array(keys), layers=np.array(C.TARGET_LAYERS), x=x)
    print(f"shard {args.shard}: done {len(rows)} rows {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
