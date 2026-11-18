"""Stage 3b: exact + near-duplicate dedup within and across domains (guide §9 steps 6-7), diversity ranks.

Usage: python scripts/s3_dedup.py [--test] [--force]

- Exact: normalized prompt_text (global) and normalized _dedup_text (within domain).
- Near: MinHash (word n-grams) + LSH banding; each bucket is joined to its representative (star) only if the
  estimated Jaccard >= threshold. Within-domain edges use _dedup_text, cross-domain edges use _xdedup_text.
- Resolution per connected cluster: keep in the first domain of `cross_domain_keep_priority`; inside that domain keep
  `max_per_cluster` rows (default 1; opencharacter 2) by (_tier, hash). Others are dropped and counted.
- Persona rows get _group = cluster root (near-dup questions share a split group).
- Diversity: loose clusters (Jaccard >= `diversity_threshold`) within sub_domain; `_div_rank` = rank in the loose
  cluster (0 = first). Samplers prefer low _div_rank -> one row per near-topic before seconds.
Outputs data/processed[/test]/pool/{domain}/{sub_domain}.parquet and pool/dedup_stats.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xxhash  # noqa: E402

from common import load_config, p, update_inventory, write_json  # noqa: E402
from textutils import norm_key, stable_hash  # noqa: E402

CFG = load_config()
D = CFG["dedup"]
NP = D["num_perm"]
MERSENNE = np.uint64((1 << 61) - 1)
_rng = np.random.RandomState(CFG["seed"])
PA = _rng.randint(1, (1 << 61) - 1, size=NP, dtype=np.uint64)
PB = _rng.randint(0, (1 << 61) - 1, size=NP, dtype=np.uint64)
_TOK = re.compile(r"\w+", re.U)


def shingles(text: str, n: int) -> np.ndarray:
    w = _TOK.findall(text.lower())
    if len(w) < n:
        grams = [" ".join(w)] if w else [""]
    else:
        grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return np.fromiter((xxhash.xxh32_intdigest(g.encode("utf-8")) for g in set(grams)), dtype=np.uint64)


def minhash(text: str, n: int) -> np.ndarray:
    h = shingles(text, n)
    # (a*h + b) mod p over uint64 (wraps, then mod) -> min per permutation; 32-bit result is enough
    v = (np.outer(h, PA) + PB) % MERSENNE
    return (v.min(axis=0) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _mh_chunk(args):
    texts, n = args
    return np.stack([minhash(t, n) for t in texts]) if texts else np.zeros((0, NP), np.uint32)


def signatures(texts: list[str], n: int, workers: int) -> np.ndarray:
    chunks = [texts[i:i + 4000] for i in range(0, len(texts), 4000)]
    with Pool(workers) as pool:
        res = pool.map(_mh_chunk, [(c, n) for c in chunks])
    return np.concatenate(res) if res else np.zeros((0, NP), np.uint32)


def optimal_br(threshold: float):
    from datasketch.lsh import _optimal_param
    return _optimal_param(threshold, NP, 0.5, 0.5)


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def lsh_edges(sig: np.ndarray, idx: np.ndarray, threshold: float, key: np.ndarray | None, same: bool):
    """Star edges (rep, member) from LSH buckets over rows `idx`, verified by estimated Jaccard.
    key: per-row partition key (domain or sub_domain); same=True keeps edges inside a key, False across keys."""
    b, r = optimal_br(threshold)
    S = sig[idx]
    edges = []
    for band in range(b):
        # fast bucket hash: combine r uint32 columns
        cols = S[:, band * r:(band + 1) * r].astype(np.uint64)
        hv = np.zeros(len(idx), dtype=np.uint64)
        for c in range(r):
            hv = hv * np.uint64(1000003) ^ cols[:, c]
        order = np.argsort(hv, kind="stable")
        hs = hv[order]
        starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        sizes = np.diff(np.r_[starts, len(hs)])
        for s, z in zip(starts[sizes > 1], sizes[sizes > 1]):
            members = order[s:s + z]
            rep = members[0]
            others = members[1:]
            est = (S[others] == S[rep]).mean(axis=1)
            ok = est >= threshold
            if key is not None:
                k_ok = key[idx[others]] == key[idx[rep]]
                ok &= k_ok if same else ~k_ok
            for o in others[ok]:
                edges.append((idx[rep], idx[o]))
    return edges


def cnt(d: pd.DataFrame) -> dict:
    return {f"{a}/{b}": int(v) for (a, b), v in d.groupby(["domain", "sub_domain"]).size().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    base = p(CFG["paths"]["processed"]) / ("test" if a.test else "")
    outdir = base / "pool"
    if (outdir / "dedup_stats.json").exists() and not a.force:
        print("[skip] dedup done")
        return
    W = CFG["workers"]
    parts = [pd.read_parquet(f) for f in sorted((base / "stage3").glob("*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    print(f"[dedup] {n0:,} rows from {len(parts)} units")
    prio = {d: i for i, d in enumerate(D["cross_domain_keep_priority"])}
    df["_prio"] = df.domain.map(prio).astype(int)
    df["_h"] = df.id.map(lambda s: stable_hash(s + "dedup")).astype(np.uint64)
    df = df.sort_values(["_prio", "_tier", "_h"]).reset_index(drop=True)
    stats = {"input": n0}
    maxpc = D.get("max_per_cluster", {})
    df["_maxpc"] = df._unit.map(lambda u: maxpc.get(u, 1)).astype(int)

    # ---- exact: prompt_text global (keep first by priority)
    k = df.prompt_text.map(norm_key)
    dup = k.duplicated(keep="first")
    stats["exact_prompt_removed"] = df[dup].pipe(cnt)
    df = df[~dup].reset_index(drop=True)
    # ---- exact: _dedup_text within domain, honoring max_per_cluster
    k2 = df.domain + "\x00" + df._dedup_text.map(norm_key)
    rank = df.groupby(k2).cumcount()
    dup2 = rank >= df._maxpc
    stats["exact_dedup_text_removed"] = df[dup2].pipe(cnt)
    df = df[~dup2].reset_index(drop=True)
    print(f"    after exact: {len(df):,}")

    # ---- near-dup
    n = D["ngram"]
    sig = signatures(df._dedup_text.tolist(), n, W)
    diff = (df._xdedup_text != df._dedup_text).to_numpy()
    xsig = sig.copy()
    if diff.any():
        xsig[diff] = signatures(df._xdedup_text[diff].tolist(), n, W)
    allidx = np.arange(len(df))
    dom = df.domain.to_numpy()
    e_in = lsh_edges(sig, allidx, D["threshold"], dom, same=True)
    e_x = lsh_edges(xsig, allidx, D["threshold"], dom, same=False)
    print(f"    edges: within {len(e_in):,}, cross {len(e_x):,}")
    dsu = DSU(len(df))
    for u, v in e_in + e_x:
        dsu.union(u, v)
    root = np.array([dsu.find(i) for i in range(len(df))])
    df["_cluster"] = root
    # resolution: best domain = min _prio in cluster; within it keep top max_per_cluster (df is priority-sorted)
    best = df.groupby("_cluster")._prio.transform("min")
    cross_drop = df._prio != best
    within_rank = df[~cross_drop].groupby("_cluster").cumcount()
    within_drop = pd.Series(False, index=df.index)
    within_drop[within_rank.index] = (within_rank >= df.loc[within_rank.index, "_maxpc"]).to_numpy()
    stats["near_cross_domain_removed"] = df[cross_drop].pipe(cnt)
    stats["near_within_removed"] = df[within_drop].pipe(cnt)
    # audit sample of cross-domain removals
    ex = df[cross_drop].sample(min(50, int(cross_drop.sum())), random_state=CFG["seed"]) if cross_drop.any() else df.iloc[:0]
    if not a.test:
        with open(p(CFG["paths"]["audit"]) / "dedup_cross_domain_examples.jsonl", "w") as fh:
            for _, r in ex.iterrows():
                keep = df[(df._cluster == r._cluster) & (df._prio == best[_])].iloc[0]
                fh.write(json.dumps({"dropped_id": r.id, "dropped": r._xdedup_text[:600],
                                     "kept_id": keep.id, "kept": keep._xdedup_text[:600]}, ensure_ascii=False) + "\n")
    keepmask = ~(cross_drop | within_drop)
    sig, df = sig[keepmask.to_numpy()], df[keepmask].reset_index(drop=True)
    print(f"    after near-dup: {len(df):,}")
    # persona: split groups follow near-dup clusters
    pers = df._unit == "opencharacter"
    df.loc[pers, "_group"] = "c" + df.loc[pers, "_cluster"].astype(str)

    # ---- diversity rank: loose clusters within sub_domain
    sub = (df.domain + "/" + df.sub_domain).to_numpy()
    e_div = lsh_edges(sig, np.arange(len(df)), D.get("diversity_threshold", 0.5), sub, same=True)
    dsu = DSU(len(df))
    for u, v in e_div:
        dsu.union(u, v)
    df["_div_cluster"] = np.array([dsu.find(i) for i in range(len(df))])
    df["_div_rank"] = df.assign(_r=df._h).sort_values("_r").groupby("_div_cluster").cumcount().reindex(df.index)
    stats["diversity_loose_clusters"] = int(df._div_cluster.nunique())
    stats["output"] = int(len(df))

    for (d, s), g in df.groupby(["domain", "sub_domain"]):
        o = outdir / d / f"{s}.parquet"
        o.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns=["_prio", "_h", "_maxpc"]).to_parquet(o, index=False)
    stats["per_sub_domain"] = df.pipe(cnt)
    write_json(outdir / "dedup_stats.json", stats)
    if not a.test:
        update_inventory("dedup", **{k: v for k, v in stats.items() if not isinstance(v, dict)})
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
