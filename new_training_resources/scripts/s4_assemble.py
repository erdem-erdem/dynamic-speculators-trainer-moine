"""Stage 4: fixed holdout + mix assembly (guide §9 steps 9-12).

Usage:
  python scripts/s4_assemble.py --mix default                      # ~1M (scale from config)
  python scripts/s4_assemble.py --mix default --scale 0.5          # 500K variant
  python scripts/s4_assemble.py --mix default --rows math=300000,persona_roleplay=50000 --name more_math
  python scripts/s4_assemble.py --mix default --sub formal_structured.sql=80000 --name more_sql
  python scripts/s4_assemble.py --mix math_heavy_example          # any mix defined in config.yaml `mixes`

Holdout (validation/test) is created once (data/processed/holdout.parquet) from the full curated pool with the default
domain rules, and is identical for every mix and scale. Train rows of any mix are sampled from pool minus holdout
(minus rows sharing a split group with a holdout row), so no mix can leak into the holdout.

Mix semantics: `total_rows` (train+val+test; train = total*scale - holdout) or `train_rows` (train only). `--rows`
overrides train rows per domain. `--sub d.s=N` fixes train rows of one sub_domain; remaining sub_domains share the rest.
Sampling inside a domain: greedy over rows ordered by (_tier, _div_rank, seeded random) under the domain's caps;
cap passes are relaxed in order if the target is not reached. Output: data/final/{name}/ with train/validation/test
.parquet + .jsonl and manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p, write_json  # noqa: E402
from textutils import stable_hash  # noqa: E402

CFG = load_config()
SEED = CFG["seed"]
BASE = p(CFG["paths"]["processed"])
POOL_DIR = BASE / "pool"                 # v2: --profile v2 -> data/processed/v2/refined_pool
HOLD_PATH = BASE / "holdout.parquet"     # v2: data/processed/v2/holdout.parquet
OPTIONAL_COLS = ["task_type", "schema_variant", "template_key", "formal_category"]
OUT_COLS = ["id", "domain", "sub_domain", "source_dataset", "source_subset", "source_row_id", "messages",
            "prompt_text", "template_id", "per_prompt_content_type", "prompt_tokens", "source_response_tokens",
            "meta", "license", "split", "sample_order", "persona_profile", "user_turn"]


def load_pool() -> pd.DataFrame:
    files = sorted(POOL_DIR.glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["_rand"] = df.id.map(lambda s: stable_hash(f"{SEED}:{s}"))
    return df


# ------------------------------------------------------------------ sampler
def sample_domain(cand: pd.DataFrame, target: int, dom_cfg: dict, sub_targets: dict[str, int] | None = None):
    """Greedy capped sampling. Returns index of selected rows."""
    if target <= 0 or cand.empty:
        return pd.Index([])
    sub_targets = dict(sub_targets or {})
    share = dom_cfg.get("sub_domain_share")
    if share and not sub_targets:
        subs = list(share)
        sub_targets = {s: int(round(target * share[s])) for s in subs}
    avail = cand.sub_domain.value_counts()
    # clamp fixed sub targets to what exists; the unused part flows to the free sub_domains
    fixed = {s: min(n, int(avail.get(s, 0))) for s, n in sub_targets.items() if s in avail.index}
    if sum(fixed.values()) > target:
        f = target / sum(fixed.values())
        fixed = {s: int(n * f) for s, n in fixed.items()}
    order = cand.sort_values(["_tier", "_div_rank", "_rand"]).index
    sub_arr = cand.sub_domain.loc[order].to_numpy()
    selected = np.zeros(len(order), dtype=bool)
    counts: dict = {}
    sub_count: dict = {}
    total = 0
    passes = dom_cfg.get("caps") or [{}]
    sub_caps = dom_cfg.get("sub_caps") or {}
    sub_cols = {col for spec in sub_caps.values() for col in spec}
    for caps in passes:
        cols = {col: cand[col].loc[order].astype(object).where(cand[col].loc[order].notna(), "").astype(str).str.lower().to_numpy()
                for col in set(caps) | sub_cols if col in cand}
        free_target = target - sum(fixed.values())
        for i in range(len(order)):
            if total >= target:
                break
            if selected[i]:
                continue
            s = sub_arr[i]
            if s in fixed:
                if sub_count.get(s, 0) >= fixed[s]:
                    continue
            elif fixed and sum(v for x, v in sub_count.items() if x not in fixed) >= free_target:
                continue  # free sub_domains already took the remainder
            ok, keys = True, []
            # domain-level caps: share of the domain target; sub_caps: share of the sub_domain target
            rules = [(col, spec, target, None) for col, spec in caps.items()]
            rules += [(col, spec, fixed.get(s, target), s) for col, spec in sub_caps.get(s, {}).items()]
            for col, spec, base, scope in rules:
                if col not in cols:
                    continue
                v = cols[col][i]
                lim = spec.get(v, spec.get("*"))
                if lim is None or v in ("", "nan", "none", "<na>"):
                    continue
                k = (col, v, scope)
                if counts.get(k, 0) >= lim * base:
                    ok = False
                    break
                keys.append(k)
            if not ok:
                continue
            selected[i] = True
            total += 1
            sub_count[s] = sub_count.get(s, 0) + 1
            for k in keys:
                counts[k] = counts.get(k, 0) + 1
        if total >= target:
            break
    return order[selected]


def sample_order(df: pd.DataFrame) -> pd.Series:
    """Within (split, domain): proportional interleave of sub_domains; inside a sub_domain diversity-first order."""
    out = pd.Series(0, index=df.index, dtype=np.int64)
    for _, g in df.groupby(["split", "domain"]):
        keys = []
        for _, s in g.groupby("sub_domain"):
            s = s.sort_values(["_div_rank", "_rand"])
            n = len(s)
            u = (s._rand.to_numpy() % 1000) / 1000.0
            keys.append(pd.Series((np.arange(n) + u) / n, index=s.index))
        k = pd.concat(keys)
        rank = k.sort_values(kind="stable").index
        out.loc[rank] = np.arange(len(rank))
    return out


# ------------------------------------------------------------------ holdout
def make_holdout(pool: pd.DataFrame) -> pd.DataFrame:
    path = HOLD_PATH
    if path.exists():
        return pd.read_parquet(path)
    H = CFG["holdout"]
    nv, nt = H["validation"], H["test"]
    rows = []
    for dom, g in pool.groupby("domain"):
        dcfg = CFG["domains"][dom]
        if dom in H["per_sub_domain"]:
            parts = [(s, gs) for s, gs in g.groupby("sub_domain")]
        else:
            parts = [(None, g)]
        for s, gs in parts:
            # one row per split group (groups go wholly to one split)
            gs1 = gs.sort_values("_rand").drop_duplicates("_group")
            sel = sample_domain(gs1, nv + nt, {"caps": [{}], "sub_caps": dcfg.get("sub_caps")} if s else dcfg)
            h = gs1.loc[sel].copy()
            h = h.sort_values(["sub_domain", "_rand"])
            # stratified alternate assignment by sub_domain
            h["split"] = np.where(h.groupby("sub_domain").cumcount() % 2 == 0, "validation", "test")
            # fix exact sizes
            v, t = h[h.split == "validation"], h[h.split == "test"]
            if len(v) > nv:
                h.loc[v.index[nv:], "split"] = "test"
            elif len(t) > nt:
                h.loc[t.index[nt:], "split"] = "validation"
            rows.append(h)
            print(f"    holdout {dom}/{s or '*'}: {h.split.value_counts().to_dict()}")
    H_df = pd.concat(rows)
    H_df[["id", "_group", "split"]].to_parquet(path, index=False)
    return H_df[["id", "_group", "split"]]


# ------------------------------------------------------------------ leak check
def leak_check(df: pd.DataFrame) -> dict:
    from s3_dedup import lsh_edges, signatures
    sig = signatures(df._dedup_text.tolist(), CFG["dedup"]["ngram"], CFG["workers"])
    sp = df.split.to_numpy()
    edges = lsh_edges(sig, np.arange(len(df)), CFG["dedup"]["threshold"], sp, same=False)
    drop = set()
    for u, v in edges:
        su, sv = sp[u], sp[v]
        if "train" in (su, sv):
            drop.add(u if su == "train" else v)
    res = {"cross_split_pairs": len(edges), "train_rows_removed": len(drop),
           "val_test_pairs": sum(1 for u, v in edges if {sp[u], sp[v]} == {"validation", "test"})}
    return res, df.index[list(drop)]


# ------------------------------------------------------------------ main
def parse_kv(s):
    out = {}
    for kv in (s or "").split(","):
        if kv.strip():
            k, v = kv.split("=")
            out[k.strip()] = int(float(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default="default")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--rows", default="", help="train rows per domain, e.g. math=300000,coding=100000")
    ap.add_argument("--sub", default="", help="train rows per sub_domain, e.g. formal_structured.sql=80000")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-jsonl", action="store_true")
    ap.add_argument("--test", action="store_true", help="use data/processed/test, holdout 100/100, output final/test_*")
    ap.add_argument("--only", action="store_true", help="export only the domains named in --rows (others get 0)")
    ap.add_argument("--query", default=None,
                    help="pandas query on candidate rows, e.g. \"prompt_tokens <= 2048 and sub_domain != 'editing'\"")
    ap.add_argument("--max-tier", type=int, default=None,
                    help="keep rows with _tier <= N (0 = no reserve/low-priority rows)")
    ap.add_argument("--val-rows", type=int, default=None, help="validation rows per domain (prefix of fixed holdout)")
    ap.add_argument("--test-rows", type=int, default=None, help="test rows per domain (prefix of fixed holdout)")
    ap.add_argument("--full", action="store_true", help="no sampling: every eligible pool row goes to train")
    ap.add_argument("--skip-leak-check", action="store_true")
    ap.add_argument("--profile", choices=["v1", "v2", "v3", "v4"], default="v1",
                    help="v2 / v3: refined pool (data/processed/{v2,v3}/refined_pool), its own holdout, and the "
                         "domains / mixes / holdout sections of v2/config_v2.yaml (shared by v3)")
    a = ap.parse_args()
    global BASE, POOL_DIR, HOLD_PATH
    if a.profile in ("v2", "v3", "v4"):
        import yaml
        ov = yaml.safe_load(open(p("v2/config_v2.yaml")))
        for k in ("domains", "mixes", "holdout"):
            CFG[k] = ov[k]
        POOL_DIR, HOLD_PATH = BASE / a.profile / "refined_pool", BASE / a.profile / "holdout.parquet"
    if a.test:
        BASE = BASE / "test"
        POOL_DIR, HOLD_PATH = BASE / "pool", BASE / "holdout.parquet"
        CFG["holdout"]["validation"] = CFG["holdout"]["test"] = 100
    mix = CFG["mixes"][a.mix]
    scale = a.scale if a.scale is not None else (CFG["scale"] if "total_rows" in mix else 1.0)
    name = a.name or (a.mix if scale == 1.0 else f"{a.mix}_x{scale:g}")
    pool = load_pool()
    print(f"[assemble] mix={a.mix} scale={scale} name={name}; pool {len(pool):,}")

    hold = make_holdout(pool)
    pool = pool.merge(hold[["id", "split"]], on="id", how="left")
    hold_groups = set(hold._group)
    in_hold = pool.split.notna()
    sibling = ~in_hold & pool._group.isin(hold_groups)
    print(f"    holdout rows {in_hold.sum():,}; pool rows excluded as holdout-group siblings {sibling.sum():,}")
    cand_all = pool[~in_hold & ~sibling]

    def apply_filters(d: pd.DataFrame) -> pd.DataFrame:
        if a.max_tier is not None:
            d = d[d._tier <= a.max_tier]
        if a.query:
            d = d.query(a.query, engine="python")
        return d
    cand_all = apply_filters(cand_all)
    print(f"    eligible train candidates after filters: {len(cand_all):,}")

    H = CFG["holdout"]
    sub_h = H.get("per_sub_domain_rows") or {"validation": H["validation"], "test": H["test"]}
    nhold = lambda d: ((sub_h["validation"] + sub_h["test"]) * len(CFG["domains"][d].get("sub_domain_share", {}))
                       if d in H["per_sub_domain"] else H["validation"] + H["test"])
    if "total_rows" in mix:
        train_rows = {d: int(round(n * scale)) - nhold(d) for d, n in mix["total_rows"].items()}
    else:
        train_rows = {d: int(round(n * scale)) for d, n in mix["train_rows"].items()}
    explicit = parse_kv(a.rows)
    if a.only:
        train_rows = {}
    train_rows.update(explicit)
    sub_rows = {d: dict(v) for d, v in (mix.get("sub_domain_rows") or {}).items()}
    for k, v in parse_kv(a.sub).items():
        d, s_ = k.split(".", 1)
        sub_rows.setdefault(d, {})[s_] = v
        if a.only and d not in train_rows:
            train_rows[d] = sum(sub_rows[d].values())

    picked, shortfalls = [], {}
    if a.full:
        train_rows = {d: int((cand_all.domain == d).sum()) for d in (train_rows or sorted(cand_all.domain.unique()))}
    for dom, target in train_rows.items():
        dcfg = dict(CFG["domains"][dom])
        cand = cand_all[cand_all.domain == dom]
        if a.full:
            sel = cand.index
        else:
            subt = dict(dcfg.get("sub_domain_rows") or {})
            if subt:  # domain-config sub rows describe the default 1M mix -> scale with this target
                default_train = CFG["mixes"]["default"]["total_rows"][dom] - nhold(dom)
                subt = {s_: int(round(n * target / default_train)) for s_, n in subt.items()}
            if dom in sub_rows:
                subt.update(sub_rows[dom])
            if dcfg.get("sub_domain_share") and dom in sub_rows:
                # explicit sub rows override shares; unspecified subs keep their share of the remainder
                rest = [x for x in dcfg["sub_domain_share"] if x not in sub_rows[dom]]
                remain = max(0, target - sum(sub_rows[dom].values()))
                tot_share = sum(dcfg["sub_domain_share"][x] for x in rest) or 1
                subt.update({x: int(round(remain * dcfg["sub_domain_share"][x] / tot_share)) for x in rest})
            sel = sample_domain(cand, target, dcfg, subt or None)
        got = len(sel)
        print(f"    train {dom}: target {target:,} -> {got:,}  {cand.loc[sel].sub_domain.value_counts().to_dict()}")
        if got < target:
            shortfalls[dom] = {"target": target, "got": got}
        picked.append(cand.loc[sel])
    train = pd.concat(picked)
    train["split"] = "train"
    held = pool[in_hold & pool.domain.isin(train_rows.keys())]
    final = pd.concat([train, held]).reset_index(drop=True)
    if a.skip_leak_check:
        leak = {"skipped": True}
    else:
        leak, leak_idx = leak_check(final)
        final = final.drop(index=leak_idx)
    print(f"    leak check: {leak}")
    final["sample_order"] = sample_order(final)
    # optional smaller val/test: prefix of the fixed holdout (sample_order is stratified, so prefixes stay balanced)
    for sp, n in (("validation", a.val_rows), ("test", a.test_rows)):
        if n is not None:
            final = final[(final.split != sp) | (final.sample_order < n)]
    for c in ["persona_profile", "user_turn"]:
        if c not in final:
            final[c] = None
    final = final.sort_values(["split", "domain", "sample_order"])
    out = p(CFG["paths"]["final"]) / (("test_" if a.test else "") + name)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for sp in ["train", "validation", "test"]:
        cols = OUT_COLS + [c for c in OPTIONAL_COLS if c in final]  # v4: formal task columns (null elsewhere)
        part = final[final.split == sp][cols].reset_index(drop=True)
        part.to_parquet(out / f"{sp}.parquet", index=False)
        if not a.no_jsonl:
            part.to_json(out / f"{sp}.jsonl", orient="records", lines=True, force_ascii=False)
        counts[sp] = {f"{d}/{s}": int(n) for (d, s), n in part.groupby(["domain", "sub_domain"]).size().items()}
        print(f"    {sp}: {len(part):,}")
    write_json(out / "manifest.json", {"profile": a.profile, "mix": a.mix, "name": name, "scale": scale, "train_rows_target": train_rows,
                                       "filters": {"query": a.query, "max_tier": a.max_tier, "full": a.full,
                                                   "val_rows": a.val_rows, "test_rows": a.test_rows},
                                       "sub_domain_rows": sub_rows, "shortfalls": shortfalls, "leak_check": leak,
                                       "counts": counts, "seed": SEED, "argv": sys.argv})
    print(f"    -> {out}")


if __name__ == "__main__":
    main()
