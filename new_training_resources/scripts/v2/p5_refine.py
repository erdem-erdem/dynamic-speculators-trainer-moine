"""v2 P5: build the refined pool from the v1 pool + v2 features / embeddings / clusters / OOD flags.

Per domain, in order (counts logged after every step):
  1. drop OOD-flagged rows (P4)
  2. same-meaning dedup at the domain's threshold: one row per group, the best by a light quality score
     (role-play: up to N distinct characters per question group, characters with near-identical profiles merged)
  3. opener cap: one opening phrase <= opener_max_share of its sub-domain (content-opener sub-domains)
  4. order = cluster round-robin (rank inside its k-means cluster by quality, then seeded random); science reserve
     rows rank after the strict rows of their cluster, so reserve fills thinly covered clusters first
  5. capped greedy selection to the target (v1 sampler, s4_assemble.sample_domain)
Holdout groups: rows linked at >= holdout_group_threshold (or sharing a v1 split group) share `_group`.

Writes data/processed/v2/refined_pool/{domain}/{sub}.parquet (v1 pool schema; `_div_rank` = round-robin rank,
`_group` = v2 group; v1 values kept as `_v1_div_rank`, `_v1_group`) + v2/p5_stats.json.

Usage: ./run.sh scripts/v2/p5_refine.py [--only math] [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from common import load_config, p, write_json  # noqa: E402
from textutils import stable_hash  # noqa: E402

CFG = load_config()
V2CFG = yaml.safe_load(open(p("v2/config_v2.yaml")))
R = V2CFG["refine"]
PROC = p(CFG["paths"]["processed"])
V2 = PROC / "v2"
SEED = CFG["seed"]


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ inputs
def load_domain(dom: str) -> pd.DataFrame:
    parts = []
    for f in sorted((PROC / "pool" / dom).glob("*.parquet")):
        d = pd.read_parquet(f)
        fe = pd.read_parquet(V2 / "features" / dom / f.name)
        keep = [c for c in fe.columns if c.startswith("m_") or c in
                ("id", "len_band", "has_latex", "has_code", "has_list", "has_table", "phrasing", "opener",
                 "opener_share")]
        d = d.merge(fe[keep], on="id", how="left")
        cl = pd.read_parquet(V2 / "clusters" / dom / f.name)
        d = d.merge(cl, on="id", how="left")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["_rand"] = d.id.map(lambda s: stable_hash(f"{SEED}:{s}"))
    return d


def knn_edges(ids: pd.Series, th: float):
    """Edges (i, j) between rows of `ids` (positions) with cosine >= th, from the global kNN."""
    index = pd.read_parquet(V2 / "knn" / "index.parquet", columns=["id"])
    I = np.load(V2 / "knn" / "idx.npy", mmap_mode="r")
    S = np.load(V2 / "knn" / "sim.npy", mmap_mode="r")
    pos = pd.Series(np.arange(len(ids)), index=ids.values)
    g = index.id.map(pos)  # global row -> local position (NaN if not in this frame)
    rows = np.nonzero(g.notna().values)[0]
    loc = g.values
    ii, ss = np.asarray(I[rows]), np.asarray(S[rows]).astype(np.float32)
    a_loc = np.repeat(loc[rows], ii.shape[1])
    b_loc = loc[ii.ravel()]
    m = (ss.ravel() >= th) & ~np.isnan(b_loc)
    return a_loc[m].astype(np.int64), b_loc[m].astype(np.int64), ss.ravel()[m]


def components(n, a, b):
    if len(a) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


# ------------------------------------------------------------------ quality
def quality(d: pd.DataFrame) -> np.ndarray:
    Q = R["quality"]
    q = np.ones(len(d))
    if "m_source" in d and d.domain.iat[0] == "math":
        q *= d.m_source.map(Q["numinamath_source"]).fillna(1.0).values
    if "m_gpt_pass_percentage" in d:
        q *= np.where(d.m_gpt_pass_percentage.astype(float) >= 0.999, Q["kodcode_pass_1"], 1.0)
    if "m_difficulty" in d:
        q *= d.m_difficulty.map(Q["magpie_difficulty"]).fillna(1.0).values
    if "m_sql_complexity" in d:
        q *= d.m_sql_complexity.map(Q["sql_complexity"]).fillna(1.0).values
    subs = set(Q["opener_penalty_subs"])
    content = d.domain.isin(subs) | (d.domain + "/" + d.sub_domain).isin(subs)
    t = Q["opener_penalty_from_share"]
    pen = np.clip((d.opener_share.fillna(0).values - t) / (10 * t), 0, 0.3)
    q *= np.where(content.values, 1 - pen, 1.0)
    return q


def content_opener(d):
    subs = set(R["quality"]["opener_penalty_subs"])
    return (d.domain.isin(subs) | (d.domain + "/" + d.sub_domain).isin(subs)).values


# ------------------------------------------------------------------ steps
def th_array(d: pd.DataFrame, th) -> np.ndarray:
    """Per-row threshold: a number, or {sub_domain: number, "*": default}."""
    if isinstance(th, dict):
        return d.sub_domain.map(lambda x: th.get(x, th["*"])).to_numpy(dtype=float)
    return np.full(len(d), float(th))


def sem_edges(d: pd.DataFrame, th):
    t = th_array(d, th)
    a, b, s = knn_edges(d.id, float(t.min()))
    m = s >= np.maximum(t[a], t[b])
    return a[m], b[m]


def dedup_keep_best(d: pd.DataFrame, th):
    a, b = sem_edges(d, th)
    comp = components(len(d), a, b)
    d = d.assign(_sem_group=comp)
    order = d.sort_values(["_sem_group", "_q", "_rand"], ascending=[True, False, True])
    keep = order.drop_duplicates("_sem_group").index
    return d.loc[keep], d


def persona_select(d: pd.DataFrame, th: float, target: int, stats: dict):
    P = R["persona"]
    a, b = sem_edges(d, th)
    d = d.assign(_sem_group=components(len(d), a, b))
    # merge characters with near-identical profiles
    pe = np.load(V2 / "emb" / "_extra" / "persona_profiles.npy").astype(np.float32)
    pid = pd.read_parquet(V2 / "emb" / "_extra" / "persona_profiles.ids.parquet").character_id.astype(str).values
    import torch
    x = torch.from_numpy(pe)
    ea, eb = [], []
    for s in range(0, len(x), 4096):
        sim = x[s:s + 4096] @ x.T
        r, c = torch.nonzero(sim >= P["profile_dup_threshold"], as_tuple=True)
        ea.append((r + s).numpy())
        eb.append(c.numpy())
    cc = components(len(pid), np.concatenate(ea), np.concatenate(eb))
    char_key = pd.Series(cc, index=pid)
    d["_char_key"] = d.m_character_id.astype(str).map(char_key).fillna(-1).astype(int)
    stats["characters"] = int(d.m_character_id.nunique())
    stats["character_keys_after_profile_merge"] = int(d._char_key.nunique())
    stats["question_groups"] = int(d._sem_group.nunique())
    freq = d._char_key.map(d._char_key.value_counts())
    d = d.assign(_char_freq=freq)
    k, cap = P["max_rows_per_question_group"], P["max_rows_per_character"]
    while True:
        o = d.sort_values(["_sem_group", "_char_freq", "_q", "_rand"], ascending=[True, True, False, True])
        o = o.drop_duplicates(["_sem_group", "_char_key"])           # distinct characters inside a group
        o = o[o.groupby("_sem_group").cumcount() < k]
        o = o.sort_values(["_char_key", "_q", "_rand"], ascending=[True, False, True])
        o = o[o.groupby("_char_key").cumcount() < cap]
        log(f"    persona: <= {k} per question group, <= {cap} per character -> {len(o):,}")
        if len(o) >= target or (k >= 6 and cap >= 30):
            break
        k, cap = (k + 1, cap) if k < 4 else (k, cap + 2)
    stats["per_group_cap_used"], stats["per_character_cap_used"] = k, cap
    return o, d


def opener_cap(d: pd.DataFrame, share: float):
    co = content_opener(d)
    out = []
    for s, g in d.groupby("sub_domain"):
        if not co[d.sub_domain.values == s].any():
            out.append(g)
            continue
        lim = max(50, int(share * len(g)))
        g = g.sort_values(["_q", "_rand"], ascending=[False, True])
        out.append(g[g.groupby("opener").cumcount() < lim])
    return pd.concat(out)


def round_robin_rank(d: pd.DataFrame) -> np.ndarray:
    """Rank inside (sub_domain, cluster) by quality then random; reserve rows (tier > 0) after strict rows."""
    d = d.assign(_res=(d._tier > 0).astype(int))
    o = d.sort_values(["sub_domain", "cluster_v2", "_res", "_q", "_rand"], ascending=[True, True, True, False, True])
    r = o.groupby(["sub_domain", "cluster_v2"]).cumcount()
    return r.reindex(d.index).values


def holdout_groups(d: pd.DataFrame, th: float) -> pd.Series:
    a, b, _ = knn_edges(d.id, th)
    # also link rows sharing a v1 split group (SQL database, role-play question cluster)
    g1 = d._group.astype(str).values
    first = pd.Series(np.arange(len(d))).groupby(g1).transform("first").values
    m = first != np.arange(len(d))
    a = np.concatenate([a, np.arange(len(d))[m]])
    b = np.concatenate([b, first[m]])
    comp = components(len(d), a, b)
    return pd.Series([f"v2g-{d.domain.iat[0]}-{c}" for c in comp], index=d.index)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--dry", action="store_true", help="counts only, nothing written")
    a = ap.parse_args()
    from s4_assemble import sample_domain  # v1 greedy capped sampler

    hits = pd.read_parquet(V2 / "bench_hits.parquet")
    flagged = set(hits[hits.flag].id)
    H = V2CFG["holdout"]
    all_stats = {}
    doms = [a.only] if a.only else ["general_chat", "math", "coding", "science", "persona_roleplay",
                                    "formal_structured"]
    for dom in doms:
        t0 = time.time()
        st = {}
        d = load_domain(dom)
        st["v1_pool"] = len(d)
        log(f"[{dom}] v1 pool {len(d):,}")
        if R["drop_ood_flagged"]:
            d = d[~d.id.isin(flagged)].reset_index(drop=True)
        st["after_ood"] = len(d)
        d["_q"] = quality(d)
        th = R["semdup_threshold"][dom]
        tgt = R["targets"][dom]
        n_hold = (H["validation"] + H["test"]) * (3 if dom in H["per_sub_domain"] else 1)
        if dom == "persona_roleplay":
            d, full = persona_select(d, th, int(tgt) + 0, st)
        else:
            d, full = dedup_keep_best(d, th)
        st["after_semdup"] = len(d)
        st["semdup_threshold"] = th
        d = opener_cap(d, R["caps"]["opener_max_share"])
        st["after_opener_cap"] = len(d)
        d = d.copy()
        d["_v1_div_rank"], d["_v1_group"] = d._div_rank, d._group
        d["_div_rank"] = round_robin_rank(d)
        d["_kod_pass1"] = (d.get("m_gpt_pass_percentage", pd.Series(0, index=d.index)).astype(float) >= 0.999)
        d["_reserve"] = d._tier > 0
        # targets
        caps = R["caps"].get(dom, [{}])
        sub_targets = None
        if tgt == "all":
            target = len(d)
        elif dom == "science":
            strict = int((d._tier == 0).sum())
            target = min(len(d), int(strict / (1 - tgt["reserve_max_share"])))
            caps = [{"_reserve": {"true": tgt["reserve_max_share"]}}]
        elif dom == "formal_structured":
            avail = d.sub_domain.value_counts()
            sub_targets = {s: int(avail.get(s, 0)) if v == "all" else int(v) for s, v in tgt.items()}
            target = sum(sub_targets.values())
            caps = [{}]
        elif dom == "coding":
            avail = d.sub_domain.value_counts()
            target = int(tgt)
            sub_targets = {"magicoder": int(avail.get("magicoder", 0)),
                           "tulu_personas_code": int(avail.get("tulu_personas_code", 0))}
        else:
            target = int(tgt)
        dcfg = {"caps": caps}
        if dom == "formal_structured":
            dcfg["sub_caps"] = {"tikz": R["caps"]["tikz"][0]}
        d = d.reset_index(drop=True)
        sel = sample_domain(d, target, dcfg, sub_targets)
        d = d.loc[sel]
        st["target"], st["refined"] = target, len(d)
        d["_group"] = holdout_groups(d.reset_index(drop=True), R["holdout_group_threshold"]).values
        st["holdout_groups"] = int(d._group.nunique())
        st["by_sub_domain"] = d.sub_domain.value_counts().to_dict()
        st["secs"] = round(time.time() - t0)
        log(f"[{dom}] after_ood {st['after_ood']:,} semdup {st['after_semdup']:,} opener {st['after_opener_cap']:,} "
            f"-> target {target:,} refined {len(d):,} ({st['secs']}s) {st['by_sub_domain']}")
        all_stats[dom] = st
        if not a.dry:
            pool_cols = list(pd.read_parquet(next((PROC / "pool" / dom).glob("*.parquet"))).columns)
            extra = ["_v1_div_rank", "_v1_group", "_q", "_sem_group", "cluster_v2", "centroid_sim", "_reserve",
                     "_kod_pass1", "opener", "phrasing", "len_band"]
            for s, g in d.groupby("sub_domain"):
                out = V2 / "refined_pool" / dom / f"{s}.parquet"
                out.parent.mkdir(parents=True, exist_ok=True)
                g[[c for c in pool_cols if c in g] + [c for c in extra if c in g]].to_parquet(out, index=False)
    sp = V2 / ("p5_stats_dry.json" if a.dry else "p5_stats.json")
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.update(all_stats)
    write_json(sp, old)


if __name__ == "__main__":
    main()
