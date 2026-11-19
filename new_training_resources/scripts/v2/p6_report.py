"""v2 P6: v2/REPORT.md — measured v1 vs v2 tables (pool and 1M mixes) + audit/v2/summary.json.

Usage: ./run.sh scripts/v2/p6_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
V2 = PROC / "v2"
FIN = p(CFG["paths"]["final"])


def features():
    fs = [pd.read_parquet(f) for f in sorted((V2 / "features").glob("*/*.parquet"))]
    f = pd.concat(fs, ignore_index=True)
    cl = pd.concat([pd.read_parquet(x) for x in sorted((V2 / "clusters").glob("*/*.parquet"))], ignore_index=True)
    return f.merge(cl, on="id", how="left")


def split_ids(name):
    out = []
    for sp in ["train", "validation", "test"]:
        d = pd.read_parquet(FIN / name / f"{sp}.parquet", columns=["id"])
        out.append(d.assign(split=sp))
    return pd.concat(out)


def md(df):
    return df.to_markdown()


def main():
    F = features()
    F["key"] = F.domain + "/" + F.sub_domain
    sets = {"v1 pool": F.id, "v2 refined pool": split_ids("refined_pool").id,
            "v1 1M (default)": split_ids("default").id, "v2 1M (refined_1m)": split_ids("refined_1m").id}
    sel = {k: F[F.id.isin(set(v))] for k, v in sets.items()}
    n_clusters = F.groupby("key").cluster_v2.nunique()
    st = json.loads((V2 / "p5_stats.json").read_text())
    L = ["# v2 REPORT — refined subsets of the v1 pool", "",
         "Measured from the pipeline outputs (`scripts/v2/p6_report.py`). Recipe: `v2/config_v2.yaml`; steps: "
         "`v2/PROGRESS.md`. v1 outputs are unchanged.", ""]

    # 1. sizes
    L += ["## 1. Rows per domain", ""]
    t = pd.DataFrame({k: v.domain.value_counts() for k, v in sel.items()}).fillna(0).astype(int)
    t.loc["**total**"] = t.sum()
    L += [md(t), ""]
    hold = pd.read_parquet(V2 / "holdout.parquet")
    L += ["v2 validation / test (from the refined pool): " + ", ".join(
        f"{d} {g.split.value_counts().get('validation', 0):,} / {g.split.value_counts().get('test', 0):,}"
        for d, g in hold.groupby("domain")) + " (formal: 1,000 / 1,000 per sub-domain).", ""]

    # 2. funnel
    L += ["## 2. v2 funnel per domain (refined pool)", ""]
    cols = ["v1_pool", "after_ood", "after_copy_dedup", "after_opener_cap", "removed_as_holdout_neighbours", "train",
            "refined_total"]
    L += [md(pd.DataFrame({d: {c: s.get(c) for c in cols} for d, s in st.items()}).T), ""]
    L += [f"Science train reserve share: {st['science'].get('train_reserve_share', 0):.1%} "
          f"(tiers {st['science'].get('train_tiers')}); v1 1M: 32 %.", "",
          f"Role-play: {st['persona_roleplay'].get('question_groups'):,} question groups, "
          f"{st['persona_roleplay'].get('characters'):,} characters; caps used: <= "
          f"{st['persona_roleplay'].get('per_group_cap')} characters per question group, <= "
          f"{st['persona_roleplay'].get('per_character_cap')} rows per character.", ""]

    # 3. sub-domain mix
    L += ["## 3. Sub-domain shares inside each domain", ""]
    rows = []
    for k, v in sel.items():
        s = v.groupby("domain").sub_domain.value_counts(normalize=True).rename(k)
        rows.append(s)
    t = (pd.concat(rows, axis=1).fillna(0) * 100).round(1)
    L += [md(t), ""]

    # 4. topic coverage
    L += ["## 4. Topic coverage (k-means clusters on Qwen3-Embedding-0.6B, per sub-domain)", "",
          "`touched` = share of the sub-domain's clusters with at least one row; `top10` = share of rows in the 10 "
          "largest clusters (lower = more even); `eff` = effective number of clusters, exp(entropy) / k "
          "(1.0 = perfectly even).", ""]
    rows = {}
    for k, v in sel.items():
        g = v.groupby("key")
        touched = g.cluster_v2.nunique() / n_clusters
        top10 = g.cluster_v2.apply(lambda s: s.value_counts().head(10).sum() / len(s))
        eff = g.cluster_v2.apply(lambda s: float(np.exp(-(s.value_counts(normalize=True) *
                                                          np.log(s.value_counts(normalize=True))).sum())))
        eff = eff / n_clusters
        rows[(k, "touched")] = touched
        rows[(k, "top10")] = top10
        rows[(k, "eff")] = eff
    t = (pd.DataFrame(rows) * 100).round(1)
    keep = [c for c in t.columns if c[0] in ("v1 1M (default)", "v2 1M (refined_1m)")]
    L += ["1M mixes:", "", md(t[keep]), ""]
    keep = [c for c in t.columns if c[0] in ("v1 pool", "v2 refined pool")]
    L += ["Pools:", "", md(t[keep]), ""]

    # 5. properties
    L += ["## 5. Properties (share of rows, %)", ""]
    for col, title in [("len_band", "prompt length (tokens)"), ("phrasing", "phrasing")]:
        t = pd.DataFrame({k: v[col].value_counts(normalize=True) for k, v in sel.items()}).fillna(0)
        L += [f"**{title}**", "", md((t * 100).round(1)), ""]
    t = pd.DataFrame({k: v[["has_latex", "has_code", "has_list", "has_table"]].mean() for k, v in sel.items()})
    L += ["**format markers**", "", md((t * 100).round(1)), ""]

    # 6. source labels
    L += ["## 6. Source labels inside domains (share of the sub-domain / domain, %)", ""]
    specs = [("math", None, "m_source", "NuminaMath source"),
             ("coding", "kodcode", "m_subset", "KodCode subset"),
             ("coding", "kodcode", "m_gpt_difficulty", "KodCode difficulty"),
             ("coding", "magicoder", "m_lang", "Magicoder language"),
             ("general_chat", None, "m_difficulty", "Magpie difficulty"),
             ("formal_structured", "sql", "m_sql_complexity", "SQL complexity"),
             ("formal_structured", "tikz", "m_source", "TikZ source")]
    for dom, sub, col, title in specs:
        t = {}
        for k, v in sel.items():
            x = v[(v.domain == dom) & ((v.sub_domain == sub) if sub else True)]
            t[k] = x[col].value_counts(normalize=True)
        t = (pd.DataFrame(t).fillna(0) * 100).round(1)
        L += [f"**{title}**", "", md(t), ""]
    k = sel["v2 refined pool"]
    kod = k[k.sub_domain == "kodcode"].m_gpt_pass_percentage.astype(float)
    k1 = sel["v1 pool"]
    kod1 = k1[k1.sub_domain == "kodcode"].m_gpt_pass_percentage.astype(float)
    L += [f"KodCode rows solved by every model (pass 100 %): v1 pool {(kod1 >= 0.999).mean():.1%} → v2 refined "
          f"{(kod >= 0.999).mean():.1%}.", ""]
    oc = k[k.domain == "persona_roleplay"]
    L += [f"Role-play in v2 refined pool: {oc.m_question_id.nunique():,} distinct questions, "
          f"{oc.m_character_id.nunique():,} characters, {len(oc) / oc.m_question_id.nunique():.2f} rows per question "
          f"(v1 pool {len(k1[k1.domain == 'persona_roleplay']) / k1[k1.domain == 'persona_roleplay'].m_question_id.nunique():.2f}).", ""]

    # 7. OOD
    p4 = json.loads((V2 / "p4_stats.json").read_text())
    L += ["## 7. OOD overlap removed", "",
          f"{p4['flagged_rows']:,} pool rows flagged and excluded (by OOD set: {p4['by_bench']}). "
          "Sets: RedHatAI/speculator_benchmarks @ 2ae86aff (8 files) + GSM8K test.", ""]
    (p("v2") / "REPORT.md").write_text("\n".join(L))
    summ = {k: {"rows": int(len(v)), "by_domain": v.domain.value_counts().to_dict()} for k, v in sel.items()}
    write_json(p(CFG["paths"]["audit"]) / "v2" / "summary.json", summ)
    print("v2/REPORT.md written")


if __name__ == "__main__":
    main()
