"""WINPROBE stage 4 (2026-12-03): SAE (up-projection) window features, trained and random-init.

    CUDA_VISIBLE_DEVICES=4 python extract_sae.py --shard 0 --nshards 4

One target forward per probe row (stopped after layer 34) with hooks on layers 18 and 34. Every window's per-token
states are standardized and encoded by each SAE (L{18,34} × {2x,4x} × {trained, init}); codes are pooled by mean
and last token. Writes feats/sae_shard{I}.npz: ids, keys, and per SAE `S{L}-{w}x[-rand]` an array
[n, K, 2 pools, m] float16 (NaN where a window does not exist).
`--kind mlp` (bonus): the dense MLP up-projection (L{18,34} × 2x × {trained, init}) into feats/mlp_shard{I}.npz,
arrays `M{L}-2x[-rand]`.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

import common as C
from train_sae import Stop, load_sae, tag

sys.path.insert(0, str(C.ROOT / "scripts/dflash_port/longhorizon"))
from drift import load_target  # noqa: E402

LAYERS = (18, 34)
WIDTHS = {"sae": (2, 4), "mlp": (2,)}
PREFIX = {"sae": "S", "mlp": "M"}


def states_18_34(model, ids):
    got = {}

    def mk(layer):
        def hook(mod, inp, out):
            got[layer] = (out[0] if isinstance(out, tuple) else out)[0]
            if layer == max(LAYERS):
                raise Stop
        return hook

    hs = [model.model.layers[L - 1].register_forward_hook(mk(L)) for L in LAYERS]
    try:
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    except Stop:
        pass
    finally:
        for h in hs:
            h.remove()
    return got


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--kind", choices=["sae", "mlp"], default="sae")
    args = ap.parse_args()
    out = C.OUT / "feats" / f"{args.kind}_shard{args.shard}.npz"
    if out.exists():
        print("done already")
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    rows = rows[rows.split == "probe"].sort_values("id").reset_index(drop=True).iloc[args.shard::args.nshards]
    win = pd.read_parquet(C.OUT / "windows.parquet")
    keys = C.window_keys()
    saes = {}
    pre = PREFIX[args.kind]
    for L in LAYERS:
        for w in WIDTHS[args.kind]:
            saes[f"{pre}{L}-{w}x"] = (L, *load_sae(C.OUT / "sae" / f"{tag(args.kind, L, w)}.pt"))
            saes[f"{pre}{L}-{w}x-rand"] = (L, *load_sae(C.OUT / "sae" / f"{tag(args.kind, L, w)}_init.pt"))
    feats = {name: np.full((len(rows), len(keys), 2, s.m), np.nan, np.float16) for name, (L, s, std) in saes.items()}
    model = load_target("cuda")
    t0 = time.time()
    for n, r in enumerate(rows.itertuples(index=False)):
        ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
        st = states_18_34(model, ids)
        p = r.prompt_tokens
        w = win[win.id == r.id].set_index("key")
        for k in keys:
            if k not in w.index:
                continue
            s0, e0 = p + int(w.loc[k, "start"]), p + int(w.loc[k, "end"])
            j = keys.index(k)
            for name, (L, s, std) in saes.items():
                z = s.encode(std(st[L][s0:e0])).float()
                feats[name][n, j, 0] = z.mean(0).cpu().numpy()
                feats[name][n, j, 1] = z[-1].cpu().numpy()
        del st
        if (n + 1) % 20 == 0:
            print(f"shard {args.shard}: {n + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    for name, x in feats.items():
        if np.isinf(x).any():
            raise RuntimeError(f"{name}: infinite features")
    np.savez(out, ids=rows.id.to_numpy(), keys=np.array(keys), **feats)
    print(f"shard {args.shard}: done {len(rows)} rows {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
