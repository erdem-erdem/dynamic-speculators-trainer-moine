"""Overlap of our prompt pools with mlabonne/open-perfectblend (@ af60f3c1).

Stages (resumable; outputs in data/processed/perfectblend/, report in audit/perfectblend/):
  extract  PB prompts = first human turn of every conversation (+ count of human turns); normalised keys
  embed    Qwen3-Embedding-0.6B of PB prompts, same settings as our pool (GPU 0 only)
  match    for every row of the v1 pool: exact match (strict and loose normalisation, on the content text and on the
           full prompt), nearest PB prompt (cosine, top-5) and word-3-gram Jaccard with the top-1; and for every PB
           prompt its nearest pool row
  (report: scripts/perfectblend/pb_report.py)

Comparison text on our side: `_dedup_text` (the content without our templates: question for role-play / SQL,
description for TikZ, statement for Lean) for embeddings and Jaccard; exact matches also checked on `prompt_text`.

Usage: CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/perfectblend/pb_compare.py [extract|embed|match|all]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p  # noqa: E402
from textutils import stable_hash  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
OUT = PROC / "perfectblend"
RAW = ROOT / "data" / "raw" / "perfectblend"
PB_REV = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
W = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")
ALNUM = re.compile(r"[^a-z0-9]+")


def strict_key(t: str) -> int:
    return stable_hash(" ".join(str(t).lower().split()))


def loose_key(t: str) -> int:
    return stable_hash(ALNUM.sub("", str(t).lower()))


def sh(t):
    w = W.findall(str(t).lower())
    return set(zip(w, w[1:], w[2:]))


# ------------------------------------------------------------------ extract
def step_extract():
    f = OUT / "pb_prompts.parquet"
    if f.exists():
        print("extract exists")
        return
    t0 = time.time()
    rows = []
    for fp in sorted(glob.glob(str(RAW / "*.parquet"))):
        d = pd.read_parquet(fp)
        for conv, src in zip(d.conversations, d.source):
            hum = [x["value"] for x in conv if x["from"] in ("human", "user")]
            first = hum[0] if hum else ""
            rows.append((src, first, len(hum)))
    pb = pd.DataFrame(rows, columns=["source", "prompt", "n_human_turns"])
    pb.insert(0, "pb_idx", np.arange(len(pb)))
    pb["strict_key"] = pb.prompt.map(strict_key)
    pb["loose_key"] = pb.prompt.map(loose_key)
    pb["chars"] = pb.prompt.str.len()
    OUT.mkdir(parents=True, exist_ok=True)
    pb.to_parquet(f, index=False)
    print(f"extract: {len(pb):,} PB prompts ({(pb.prompt == '').sum()} empty) in {time.time() - t0:.0f}s")
    print(pb.source.value_counts().to_string())
    print("duplicate prompts inside PB (strict):", int(pb.strict_key.duplicated().sum()))


# ------------------------------------------------------------------ embed
def step_embed():
    f = OUT / "pb_emb.npy"
    if f.exists():
        print("embed exists")
        return
    from p2_embed import Embedder
    pb = pd.read_parquet(OUT / "pb_prompts.parquet", columns=["pb_idx", "prompt", "strict_key"])
    pb = pb.drop_duplicates("strict_key")  # PB repeats prompts (several answers per question): embed each once
    pb[["pb_idx", "strict_key"]].to_parquet(OUT / "pb_unique.parquet", index=False)
    emb = Embedder()
    t0 = time.time()
    out = np.zeros((len(pb), 1024), dtype=np.float16)
    B = 200_000
    for s in range(0, len(pb), B):
        out[s:s + B] = emb(pb.prompt.iloc[s:s + B].fillna("").tolist())
        print(f"  embedded {min(s + B, len(pb)):,}/{len(pb):,} ({time.time() - t0:.0f}s)", flush=True)
    np.save(OUT / "pb_emb.tmp.npy", out)
    os.replace(OUT / "pb_emb.tmp.npy", f)


# ------------------------------------------------------------------ match
TXT_A = TXT_B = PAIRS = None


def jac_job(rng):
    lo, hi = rng
    return np.array([len((a := sh(TXT_A[i])) & (b := sh(TXT_B[i]))) / max(1, len(a | b)) for i in range(lo, hi)],
                    dtype=np.float32)


def step_match():
    global TXT_A, TXT_B
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "GPU 0 only"
    f = OUT / "pool_vs_pb.parquet"
    if f.exists():
        print("match exists")
        return
    t0 = time.time()
    pb = pd.read_parquet(OUT / "pb_prompts.parquet")
    # our v1 pool, in the order of the P3 kNN index (= embedding order)
    idx = pd.read_parquet(PROC / "v2" / "knn" / "index.parquet")
    parts = []
    for (d, s), _ in idx.groupby(["domain", "sub_domain"], sort=False):
        parts.append(pd.read_parquet(PROC / "pool" / d / f"{s}.parquet",
                                     columns=["id", "source_dataset", "_dedup_text", "prompt_text"]))
    pool = pd.concat(parts, ignore_index=True)
    assert (pool.id.values == idx.id.values).all()
    pool["domain"], pool["sub_domain"] = idx.domain.values, idx.sub_domain.values
    # exact
    sk = set(pb.strict_key)
    lk = set(pb.loose_key)
    pool["exact_content"] = pool._dedup_text.map(strict_key).isin(sk)
    pool["exact_prompt"] = pool.prompt_text.map(strict_key).isin(sk)
    pool["loose_content"] = pool._dedup_text.map(loose_key).isin(lk)
    pool["loose_prompt"] = pool.prompt_text.map(loose_key).isin(lk)
    print(f"exact keys done {time.time() - t0:.0f}s: strict content {pool.exact_content.sum():,} prompt "
          f"{pool.exact_prompt.sum():,}; loose content {pool.loose_content.sum():,}", flush=True)
    # which PB row matches (first by strict content key, else loose)
    first_s = pb.drop_duplicates("strict_key").set_index("strict_key").pb_idx
    first_l = pb.drop_duplicates("loose_key").set_index("loose_key").pb_idx
    m_s = pool._dedup_text.map(strict_key).map(first_s)
    m_l = pool._dedup_text.map(loose_key).map(first_l)
    pool["exact_pb_idx"] = m_s.fillna(m_l).fillna(-1).astype(np.int64)

    # embeddings: pool (from P2 files, same order as idx) vs PB
    dev = torch.device("cuda")
    files = sorted(f for f in (PROC / "v2" / "emb").glob("*/*.npy") if f.parent.name != "_extra")
    Q = np.concatenate([np.load(x) for x in files])
    assert len(Q) == len(pool)
    K = torch.from_numpy(np.load(OUT / "pb_emb.npy")).to(dev)
    uniq = pd.read_parquet(OUT / "pb_unique.parquet")  # row u of K = PB prompt uniq.pb_idx[u]
    k = 5
    top_s = np.zeros((len(Q), k), dtype=np.float16)
    top_i = np.zeros((len(Q), k), dtype=np.int32)
    pb_best_s = torch.full((len(K),), -2.0, device=dev)
    pb_best_i = torch.full((len(K),), -1, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for s in range(0, len(Q), 8192):
            q = torch.from_numpy(Q[s:s + 8192]).to(dev)
            sim = q @ K.T
            v, i = sim.topk(k, dim=1)
            top_s[s:s + len(q)] = v.cpu().numpy()
            top_i[s:s + len(q)] = i.int().cpu().numpy()
            cv, ci = sim.max(0)
            better = cv.float() > pb_best_s
            pb_best_s = torch.where(better, cv.float(), pb_best_s)
            pb_best_i = torch.where(better, ci + s, pb_best_i)
            if (s // 8192) % 40 == 0:
                print(f"  knn {s:,}/{len(Q):,} {time.time() - t0:.0f}s", flush=True)
    pool["cos1"] = top_s[:, 0].astype(np.float32)
    pool["pb_idx1"] = uniq.pb_idx.values[top_i[:, 0]]
    pool["cos5_min"] = top_s[:, -1].astype(np.float32)
    pool["n_pb_ge_090"] = (top_s.astype(np.float32) >= 0.90).sum(1).astype(np.int8)
    # word overlap with the nearest PB prompt (rows with cos >= 0.80) and with the exact-match PB row
    cand = np.nonzero(pool.cos1.values >= 0.80)[0]
    TXT_A = pool._dedup_text.values[cand]
    TXT_B = pb.prompt.values[pool.pb_idx1.values[cand]]
    chunks = [(i, min(i + 20000, len(cand))) for i in range(0, len(cand), 20000)]
    with Pool(64) as ps:
        J = np.concatenate(ps.map(jac_job, chunks)) if chunks else np.zeros(0, dtype=np.float32)
    pool["jacc1"] = np.float32(np.nan)
    pool.loc[cand, "jacc1"] = J
    print(f"jaccard on {len(cand):,} pairs {time.time() - t0:.0f}s", flush=True)
    pool.drop(columns=["_dedup_text", "prompt_text"]).to_parquet(f, index=False)
    u = pd.DataFrame({"strict_key": uniq.strict_key.values, "best_cos": pb_best_s.cpu().numpy(),
                      "best_pool_row": pb_best_i.cpu().numpy()})
    pbm = pb[["pb_idx", "strict_key"]].merge(u, on="strict_key", how="left").drop(columns="strict_key")
    pbm.to_parquet(OUT / "pb_vs_pool.parquet", index=False)
    print(f"match done {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="all", choices=["extract", "embed", "match", "all"])
    a = ap.parse_args()
    if a.step in ("extract", "all"):
        step_extract()
    if a.step in ("embed", "all"):
        step_embed()
    if a.step in ("match", "all"):
        step_match()


if __name__ == "__main__":
    main()
