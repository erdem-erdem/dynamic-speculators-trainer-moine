"""v2 P5: build the refined pool and its validation / test split from the v1 pool + v2 signals.

Per domain (counts logged after every step, all knobs in v2/config_v2.yaml `refine`):
  1. drop OOD-flagged rows (P4)
  2. delete true copies only: cosine >= copy_cosine AND word-3-gram Jaccard >= copy_jaccard (P3b); Lean: equal
     canonical form, or cosine >= 0.99 with Jaccard >= 0.8. One row per copy group is kept, the best by a light
     quality score. Role-play: question groups (same question_id or copy rule); <= N distinct characters per group,
     <= M rows per character (characters with near-identical profiles count as one).
  3. opener cap: one opening phrase <= opener_max_share of its sub-domain (content-opener sub-domains)
  4. order: cluster round-robin (rank inside the k-means cluster by quality, then seeded random); near-copies
     (cosine >= soft_cosine to an earlier row in that order) are demoted behind every first-of-its-kind row;
     science: strict rows, then reserve tier 1, then tier 2
  5. holdout: validation / test drawn first in that order, spread over sub-domains and clusters; rows that are kNN
     neighbours (cosine >= neighbour_cosine) of a holdout row, or share its SQL database / role-play question
     group, are removed from the pool
  6. train: capped greedy selection (v1 sampler) to target - holdout; "~N" targets finish the last round-robin
     round, so counts land naturally just above N

Writes data/processed/v2/refined_pool/{domain}/{sub}.parquet (v1 pool schema; `_div_rank` = v2 order,
`_group` = id; v1 values kept as `_v1_div_rank`, `_v1_group`), data/processed/v2/holdout.parquet,
v2/p5_stats.json. The v1 pool is only read.

v3 profile (--profile v3): v3/config_v3.yaml is merged over the v2 recipe; adds step 1b, external exclusion
(drop whole sources, drop rows that are copies of mlabonne/open-perfectblend); outputs in data/processed/v3/.

Usage: ./run.sh scripts/v2/p5_refine.py [--profile v3] [--only math] [--dry]
"""
from __future__ import annotations

import argparse
import json
import re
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
V2 = PROC / "v2"          # inputs (P1-P4 signals) always come from v2
OUTD = V2                 # outputs: data/processed/{profile}/
SEED = CFG["seed"]
SOFT_OFFSET = 10**7
NUM = re.compile(r"\d+(?:\.\d+)?")


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ shared inputs
class Graph:
    """Global kNN (P3) and lexical edges (P3b), addressed by pool id."""

    def __init__(self):
        idx = pd.read_parquet(V2 / "knn" / "index.parquet", columns=["id"])
        self.gid = pd.Series(np.arange(len(idx)), index=idx.id.values)
        self.I = np.load(V2 / "knn" / "idx.npy", mmap_mode="r")
        self.S = np.load(V2 / "knn" / "sim.npy", mmap_mode="r")
        e = np.load(V2 / "knn" / "edges_093.npy")
        sj = np.load(V2 / "knn" / "edges_093_sim_jacc.npy")
        self.ea, self.eb, self.es, self.ej = e[0], e[1], sj[0], sj[1]
        self.lean_canon = pd.read_parquet(V2 / "lean_canonical.parquet").set_index("id").canon

    def local(self, ids: pd.Series):
        """global row -> local position (or -1) for the rows in `ids`."""
        loc = np.full(len(self.gid), -1, dtype=np.int64)
        loc[self.gid.loc[ids.values].values] = np.arange(len(ids))
        return loc

    def lex_edges(self, ids: pd.Series):
        loc = self.local(ids)
        a, b = loc[self.ea], loc[self.eb]
        m = (a >= 0) & (b >= 0)
        return a[m], b[m], self.es[m], self.ej[m]

    def knn(self, ids: pd.Series, th: float):
        """Directed kNN edges (local a -> local b) with cosine >= th, both rows in `ids`."""
        loc = self.local(ids)
        g = self.gid.loc[ids.values].values
        I = np.asarray(self.I[g])
        S = np.asarray(self.S[g]).astype(np.float32)
        a = np.repeat(np.arange(len(ids)), I.shape[1])
        b = loc[I.ravel()]
        m = (S.ravel() >= th) & (b >= 0)
        return a[m], b[m]


def components(n, a, b):
    if len(a) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def load_domain(dom: str) -> pd.DataFrame:
    parts = []
    for f in sorted((PROC / "pool" / dom).glob("*.parquet")):
        d = pd.read_parquet(f)
        fe = pd.read_parquet(V2 / "features" / dom / f.name)
        keep = [c for c in fe.columns if c.startswith("m_") or c in
                ("id", "len_band", "has_latex", "has_code", "has_list", "has_table", "phrasing", "opener",
                 "opener_share")]
        d = d.merge(fe[keep], on="id", how="left")
        d = d.merge(pd.read_parquet(V2 / "clusters" / dom / f.name), on="id", how="left")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["_rand"] = d.id.map(lambda s: stable_hash(f"{SEED}:{s}"))
    return d


# ------------------------------------------------------------------ quality
def content_opener(d):
    subs = set(R["quality"]["opener_penalty_subs"])
    return (d.domain.isin(subs) | (d.domain + "/" + d.sub_domain).isin(subs)).values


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
    t = Q["opener_penalty_from_share"]
    pen = np.clip((d.opener_share.fillna(0).values - t) / (10 * t), 0, 0.3)
    return q * np.where(content_opener(d), 1 - pen, 1.0)


# ------------------------------------------------------------------ step 2: copies
def copy_groups(d: pd.DataFrame, G: Graph) -> np.ndarray:
    a, b, s, j = G.lex_edges(d.id)
    lean = (d.sub_domain.values == "lean")
    lc = R["lean_copy"]
    nonlean = ~lean[a] & ~lean[b]
    m = nonlean & (s >= R["copy_cosine"]) & (j >= R["copy_jaccard"])
    m |= lean[a] & lean[b] & (s >= lc["cosine"]) & (j >= lc["jaccard"])
    a, b = a[m], b[m]
    if d.domain.iat[0] in (R.get("copy_same_numbers") or []):
        # numbers must match too: the same problem with other numbers is a different problem (different answer)
        nums = d._dedup_text.map(lambda t: tuple(sorted(NUM.findall(str(t))))).to_numpy(dtype=object)
        k = np.fromiter((nums[x] == nums[y] for x, y in zip(a, b)), dtype=bool, count=len(a))
        a, b = a[k], b[k]
    if lean.any() and lc.get("canonical"):
        canon = d.id.map(G.lean_canon).where(pd.Series(lean, index=d.index))
        first = pd.Series(np.arange(len(d))).groupby(canon.values).transform("first")
        pos = np.nonzero(lean & canon.notna().values)[0]
        f = first.reindex(pos).values.astype(np.int64)
        k = f != pos
        a, b = np.concatenate([a, pos[k]]), np.concatenate([b, f[k]])
    return components(len(d), a, b)


def keep_best(d: pd.DataFrame, comp: np.ndarray) -> pd.DataFrame:
    d = d.assign(_copy_group=comp)
    o = d.sort_values(["_copy_group", "_q", "_rand"], ascending=[True, False, True])
    return d.loc[o.drop_duplicates("_copy_group").index]


def persona_select(d: pd.DataFrame, comp: np.ndarray, target: int, st: dict) -> pd.DataFrame:
    P = R["persona"]
    # question groups: copy rule (user turn) + same question_id
    qid = d.m_question_id.astype(str).values
    first = pd.Series(np.arange(len(d))).groupby(qid).transform("first").values
    a = np.concatenate([np.arange(len(d)), np.arange(len(d))])
    b = np.concatenate([first, pd.Series(np.arange(len(d))).groupby(comp).transform("first").values])
    d = d.assign(_qgroup=components(len(d), a, b))
    pe = np.load(V2 / "emb" / "_extra" / "persona_profiles.npy").astype(np.float32)
    pid = pd.read_parquet(V2 / "emb" / "_extra" / "persona_profiles.ids.parquet").character_id.astype(str).values
    import torch
    x = torch.from_numpy(pe)
    ea, eb = [], []
    for s in range(0, len(x), 4096):
        r, c = torch.nonzero((x[s:s + 4096] @ x.T) >= P["profile_dup_threshold"], as_tuple=True)
        ea.append((r + s).numpy())
        eb.append(c.numpy())
    ck = pd.Series(components(len(pid), np.concatenate(ea), np.concatenate(eb)), index=pid)
    d["_char_key"] = d.m_character_id.astype(str).map(ck).fillna(-1).astype(int)
    d["_char_freq"] = d._char_key.map(d._char_key.value_counts())
    st.update(characters=int(d.m_character_id.nunique()), character_keys=int(d._char_key.nunique()),
              question_groups=int(d._qgroup.nunique()))
    k, cap = P["max_rows_per_question_group"], P["max_rows_per_character"]
    prev, prev_k = -1, k
    while True:
        o = d.sort_values(["_qgroup", "_char_freq", "_q", "_rand"], ascending=[True, True, False, True])
        o = o.drop_duplicates(["_qgroup", "_char_key"])
        o = o[o.groupby("_qgroup").cumcount() < k]
        o = o.sort_values(["_char_key", "_q", "_rand"], ascending=[True, False, True])
        o = o[o.groupby("_char_key").cumcount() < cap]
        log(f"    persona: <= {k} characters per question group, <= {cap} rows per character -> {len(o):,}")
        if len(o) >= target or (k >= 6 and cap >= 30) or (prev_k == k >= 4 and len(o) - prev < 50):
            break  # target reached, or raising the per-character cap no longer adds rows
        prev, prev_k = len(o), k
        k, cap = (k + 1, cap) if k < 4 else (k, cap + 2)
    st.update(per_group_cap=k, per_character_cap=cap)
    return o


# ------------------------------------------------------------------ step 3 / 4
def opener_cap(d: pd.DataFrame, share: float) -> pd.DataFrame:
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


def order_rows(d: pd.DataFrame, G: Graph) -> np.ndarray:
    """v2 order key (`_div_rank`): reserve tier, round-robin rank in cluster, soft near-copy demotion."""
    o = d.sort_values(["sub_domain", "cluster_v2", "_tier", "_q", "_rand"],
                      ascending=[True, True, True, False, True])
    rr = o.groupby(["sub_domain", "cluster_v2"]).cumcount().reindex(d.index).to_numpy()
    seq = np.lexsort((d._rand.to_numpy(), rr, d._tier.to_numpy()))  # global visiting order
    soft = R["soft_cosine"]
    key = (d.domain + "/" + d.sub_domain).to_numpy(dtype=object)
    th = np.array([soft.get(k, soft["*"]) for k in key], dtype=np.float32)
    a, b = G.knn(d.id, float(th.min()))
    loc = G.local(d.id)
    g = G.gid.loc[d.id.values].values
    S = np.asarray(G.S[g]).astype(np.float32)
    I = np.asarray(G.I[g])
    # neighbour lists (both directions) with cosine >= the row's soft threshold
    nb_a, nb_b = [], []
    for col in range(I.shape[1]):
        lb = loc[I[:, col]]
        m = (lb >= 0) & (S[:, col] >= th)
        nb_a.append(np.nonzero(m)[0])
        nb_b.append(lb[m])
    na, nbv = np.concatenate(nb_a), np.concatenate(nb_b)
    na, nbv = np.concatenate([na, nbv]), np.concatenate([nbv, na])
    srt = np.argsort(na, kind="stable")
    na, nbv = na[srt], nbv[srt]
    starts = np.searchsorted(na, np.arange(len(d) + 1))
    chosen = np.zeros(len(d), dtype=bool)
    demoted = np.zeros(len(d), dtype=bool)
    for x in seq:
        nbr = nbv[starts[x]:starts[x + 1]]
        if chosen[nbr].any():
            demoted[x] = True
        else:
            chosen[x] = True
    return rr + SOFT_OFFSET * demoted, demoted


# ------------------------------------------------------------------ step 5: holdout
def pick_holdout(d: pd.DataFrame, G: Graph, dom: str):
    H = R["holdout"]
    per_sub = H["per_sub_domain"].get(dom)
    nv, nt = (per_sub["validation"], per_sub["test"]) if per_sub else (H["validation"], H["test"])
    parts = [(s, g) for s, g in d.groupby("sub_domain")] if per_sub else [(None, d)]
    picked = []
    for _, g in parts:
        o = g.sort_values(["_tier", "_div_rank", "_rand"])
        o = o.drop_duplicates("_v1_group")  # one row per SQL database / role-play question group
        o = o.drop_duplicates("_hgroup") if "_hgroup" in o else o
        n = nv + nt
        if per_sub is None:
            # spread over sub-domains in proportion to their size (round-robin order inside each)
            share = g.sub_domain.value_counts(normalize=True)
            quota = (share * n).round().astype(int)
            quota.iloc[0] += n - quota.sum()
            sel = pd.concat([o[o.sub_domain == s].head(int(q)) for s, q in quota.items()])
            if len(sel) < n:
                sel = pd.concat([sel, o.drop(sel.index).head(n - len(sel))])
        else:
            sel = o.head(n)
        # stratified assignment: alternate validation / test inside each sub-domain (in round-robin order), then
        # fix the exact sizes
        sel = sel.sort_values(["sub_domain", "_tier", "_div_rank", "_rand"])
        alt = sel.groupby("sub_domain").cumcount() % 2
        split = np.where(alt.values == 0, "validation", "test")
        sel = sel.assign(split=split)
        v, t = sel.index[sel.split == "validation"], sel.index[sel.split == "test"]
        if len(v) > nv:
            sel.loc[v[nv:], "split"] = "test"
        elif len(t) > nt:
            sel.loc[t[nt:], "split"] = "validation"
        picked.append(sel)
    h = pd.concat(picked)
    # remove from the pool: near-copies of holdout rows (lexical rule, as for copies but looser) and rows sharing
    # their v1 group (SQL database, role-play question)
    a, b, s, j = G.lex_edges(d.id)
    NR = H["neighbour_rule"]
    lean = d.sub_domain.values == "lean"
    m = np.where(lean[a] | lean[b], (s >= NR["lean_cosine"]) | (j >= NR["lean_jaccard"]),
                 ((s >= NR["cosine"]) & (j >= NR["jaccard"])) | (s >= NR["cosine_any"]))
    a, b = a[m], b[m]
    pos = pd.Series(np.arange(len(d)), index=d.index)
    hp = np.zeros(len(d), dtype=bool)
    hp[pos.loc[h.index].values] = True
    near = np.zeros(len(d), dtype=bool)
    near[b[hp[a]]] = True
    near[a[hp[b]]] = True
    near |= d._v1_group.isin(set(h._v1_group)).values if dom in ("persona_roleplay", "formal_structured") else False
    near &= ~hp
    return h, d.index[near]


# ------------------------------------------------------------------ step 6: train
def parse_target(t, avail):
    if t == "all":
        return avail, False
    if isinstance(t, str) and t.startswith("~"):
        return int(t[1:]), True
    return int(t), False


def select_train(d, target, approx, dcfg, sub_targets, sample_domain):
    sel = sample_domain(d, target, dcfg, sub_targets)
    if approx and len(sel) and len(sel) < len(d):
        # finish the last round-robin round: every eligible row with the same order key or lower
        okey = d._tier.astype(np.int64) * 10**9 + d._div_rank.astype(np.int64)  # sampler order (tier first)
        last = okey.loc[sel].max()
        # rows of the same round (same tier, demotion level and round-robin rank) not yet taken; rows earlier in
        # the order that are missing were blocked by caps and stay out
        within = (okey == last) & ~d.index.isin(sel)
        extra = int(within.sum())
        if extra:
            sub_t = None
            if sub_targets:
                sub_t = {s: n + int((within & (d.sub_domain == s)).sum())
                         for s, n in sub_targets.items()}
            sel = sample_domain(d, len(sel) + extra, dcfg, sub_t)
    return sel


# ------------------------------------------------------------------ profiles / external exclusion
def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and \
            not v.get("_replace") else ({x: y for x, y in v.items() if x != "_replace"} if isinstance(v, dict) else v)
    return out


def set_profile(name: str):
    """v2: v2/config_v2.yaml. Other profiles: {name}/config_{name}.yaml `refine`, merged over v2 (`_replace: true`
    in a mapping replaces it instead of merging)."""
    global R, OUTD
    if name == "v2":
        return
    ov = yaml.safe_load(open(p(f"{name}/config_{name}.yaml")))
    R = deep_merge(V2CFG["refine"], ov.get("refine", {}))
    OUTD = PROC / name


def external_exclusion(dom: str, d: pd.DataFrame, st: dict) -> pd.DataFrame:
    """Drop whole sources (`exclude.drop_sources`) and rows that are copies of an external dataset
    (`exclude.external`: exact / punctuation-insensitive exact / near-identical, from the overlap match file)."""
    X = R.get("exclude") or {}
    for col, vals in (X.get("drop_sources", {}).get(dom) or {}).items():
        m = d[col].astype(str).isin([str(v) for v in vals])
        st[f"dropped_source_{col}"] = {str(k): int(v) for k, v in d.loc[m, col].value_counts().items()}
        d = d[~m]
    for name, e in (X.get("external") or {}).items():
        mt = pd.read_parquet(p(e["match_file"]))
        mt = mt[mt.domain == dom]
        rule = e["rule"]
        cp = pd.Series(False, index=mt.index)
        if rule.get("exact"):
            cp |= mt.exact_content | mt.exact_prompt
        if rule.get("exact_loose"):
            cp |= mt.loose_content | mt.loose_prompt
        if rule.get("near_identical"):
            ni = rule["near_identical"]
            cp |= (mt.cos1 >= ni["cosine"]) & (mt.jacc1.fillna(0) >= ni["jaccard"])
        ids = set(mt.id[cp])
        m = d.id.isin(ids)
        st[f"dropped_{name}_copies"] = int(m.sum())
        d = d[~m]
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--dry", action="store_true", help="counts only, nothing written")
    ap.add_argument("--profile", default="v2", help="v2 (default) or e.g. v3 -> v3/config_v3.yaml, data/processed/v3")
    a = ap.parse_args()
    set_profile(a.profile)
    from s4_assemble import sample_domain  # v1 greedy capped sampler

    G = Graph()
    hits = pd.read_parquet(V2 / "bench_hits.parquet")
    flagged = set(hits[hits.flag].id)
    all_stats, holds = {}, []
    doms = [a.only] if a.only else ["general_chat", "math", "coding", "science", "persona_roleplay",
                                    "formal_structured"]
    for dom in doms:
        t0 = time.time()
        st = {}
        d = load_domain(dom)
        st["v1_pool"] = len(d)
        if R["drop_ood_flagged"]:
            d = d[~d.id.isin(flagged)].reset_index(drop=True)
        st["after_ood"] = len(d)
        if R.get("exclude"):
            d = external_exclusion(dom, d, st)
            st["after_external_exclusion"] = len(d)
        d["_q"] = quality(d)
        comp = copy_groups(d, G)
        tgt = R["targets"][dom]
        if dom == "persona_roleplay":
            t, _ = parse_target(tgt, len(d))
            d = persona_select(d, comp, int(t * R["persona"].get("headroom", 1.05)), st)  # for holdout-neighbour removal
        else:
            d = keep_best(d, comp)
        st["after_copy_dedup"] = len(d)
        d = opener_cap(d, R["caps"]["opener_max_share"]).copy()
        st["after_opener_cap"] = len(d)
        d["_v1_div_rank"], d["_v1_group"] = d._div_rank, d._group
        d = d.reset_index(drop=True)
        d["_div_rank"], d["_soft_demoted"] = order_rows(d, G)
        st["soft_demoted"] = int(d._soft_demoted.sum())
        d["_kod_pass1"] = d.get("m_gpt_pass_percentage", pd.Series(0, index=d.index)).astype(float) >= 0.999
        d["_reserve"] = d._tier > 0
        if dom == "persona_roleplay":
            d["_hgroup"] = d._qgroup
        h, near = pick_holdout(d, G, dom)
        st["holdout"] = h.split.value_counts().to_dict()
        st["removed_as_holdout_neighbours"] = len(near)
        cand = d.drop(index=h.index.union(near))
        # train targets
        caps = R["caps"].get(dom, [{}])
        sub_targets, approx = None, False
        dcfg = {"caps": caps}
        if dom == "formal_structured":
            avail = cand.sub_domain.value_counts()
            hs = h.sub_domain.value_counts()
            sub_targets = {}
            for s, v in tgt.items():
                n, ap_ = parse_target(v, int(avail.get(s, 0)))
                sub_targets[s] = n if v == "all" else max(0, n - int(hs.get(s, 0)))
                approx |= ap_
            target = sum(sub_targets.values())
            dcfg = {"caps": [{}], "sub_caps": {"tikz": R["caps"]["tikz"][0]}}
        else:
            n, approx = parse_target(tgt, len(cand))
            target = n if tgt == "all" else max(0, n - len(h))
            if dom == "coding":
                avail = cand.sub_domain.value_counts()
                sub_targets = {"magicoder": int(avail.get("magicoder", 0)),
                               "tulu_personas_code": int(avail.get("tulu_personas_code", 0))}
        sel = select_train(cand, target, approx, dcfg, sub_targets, sample_domain)
        train = cand.loc[sel].assign(split="train")
        out = pd.concat([train, h])
        out["_group"] = out.id  # holdout neighbours are already removed; no sibling rule needed downstream
        st["train"], st["refined_total"] = len(train), len(out)
        st["train_by_sub_domain"] = train.sub_domain.value_counts().to_dict()
        if dom == "science":
            st["train_reserve_share"] = round(float(train._reserve.mean()), 4)
            st["train_tiers"] = train._tier.value_counts().to_dict()
        st["train_soft_demoted"] = int(train._soft_demoted.sum())
        st["secs"] = round(time.time() - t0)
        log(f"[{dom}] v1 {st['v1_pool']:,} | ood {st['after_ood']:,} | copies {st['after_copy_dedup']:,} | "
            f"opener {st['after_opener_cap']:,} | holdout {len(h):,} (-{len(near):,} neighbours) | "
            f"train {len(train):,} | total {len(out):,} ({st['secs']}s)")
        log(f"    train by sub: {st['train_by_sub_domain']}; demoted near-copies in train {st['train_soft_demoted']:,}")
        all_stats[dom] = st
        holds.append(h[["id", "split", "domain", "sub_domain"]])
        if not a.dry:
            pool_cols = list(pd.read_parquet(next((PROC / "pool" / dom).glob("*.parquet"))).columns)
            extra = ["_v1_div_rank", "_v1_group", "_q", "_copy_group", "_soft_demoted", "cluster_v2", "centroid_sim",
                     "_reserve", "_kod_pass1", "opener", "phrasing", "len_band"]
            for s, g in out.groupby("sub_domain"):
                f = OUTD / "refined_pool" / dom / f"{s}.parquet"
                f.parent.mkdir(parents=True, exist_ok=True)
                g[[c for c in pool_cols if c in g] + [c for c in extra if c in g]].to_parquet(f, index=False)
    if not a.dry:
        hp = OUTD / "holdout.parquet"
        hold = pd.concat(holds)
        if a.only and hp.exists():
            old = pd.read_parquet(hp)
            hold = pd.concat([old[~old.domain.isin(doms)], hold])
        hold.assign(_group=hold.id)[["id", "_group", "split", "domain", "sub_domain"]].to_parquet(hp, index=False)
    OUTD.mkdir(parents=True, exist_ok=True)
    sp = OUTD / ("p5_stats_dry.json" if a.dry else "p5_stats.json")
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.update(all_stats)
    write_json(sp, old)


if __name__ == "__main__":
    main()
