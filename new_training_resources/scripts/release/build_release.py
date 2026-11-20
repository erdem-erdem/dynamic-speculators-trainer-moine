"""Release package for the Hub: data shards + stats used by the README and figures.

Reads data/final/{REL_VERSION}_refined_pool/{train,validation,test}.parquet (the final dataset; v3 = decontaminated
against mlabonne/open-perfectblend) and adds a few row properties from data/processed/{REL_VERSION}/refined_pool
(topic cluster, near-copy flag, reserve tier, length band, phrasing, quality).
Writes release/data/{split}-XXXXX-of-YYYYY.parquet and release/stats.json.

Usage: ./run.sh scripts/release/build_release.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p, read_json, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
REL_VERSION = "v4"
FIN = p(CFG["paths"]["final"]) / ("refined_pool" if REL_VERSION == "v2" else f"{REL_VERSION}_refined_pool")
OUT = ROOT / "release"
ROWS_PER_SHARD = 250_000


def main():
    extra = pd.concat([pd.read_parquet(f, columns=["id", "cluster_v2", "_soft_demoted", "_tier", "len_band", "phrasing",
                                                     "_q", "has_latex" if False else "id"])
                       for f in sorted((PROC / REL_VERSION / "refined_pool").glob("*/*.parquet"))], ignore_index=True)
    extra = extra.loc[:, ~extra.columns.duplicated()]
    extra = extra.rename(columns={"cluster_v2": "topic_cluster", "_soft_demoted": "near_copy", "_tier": "reserve_tier",
                                  "len_band": "prompt_length_band", "phrasing": "phrasing", "_q": "quality_score"})
    feats = pd.concat([pd.read_parquet(f, columns=["id", "has_latex", "has_code", "has_list", "has_table"])
                       for f in sorted((PROC / "v2" / "features").glob("*/*.parquet"))], ignore_index=True)
    stats = {}
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "data").glob("*.parquet"):
        old.unlink()
    frames = {}
    for sp in ["train", "validation", "test"]:
        d = pd.read_parquet(FIN / f"{sp}.parquet")
        d = d.merge(extra, on="id", how="left", validate="one_to_one")
        d = d.merge(feats, on="id", how="left", validate="one_to_one")
        assert d.topic_cluster.notna().all()
        d["topic_cluster"] = d.topic_cluster.astype(np.int32)
        d["near_copy"] = d.near_copy.astype(bool)
        d["reserve_tier"] = d.reserve_tier.astype(np.int8)
        d["quality_score"] = d.quality_score.astype(np.float32).round(3)
        d = d.sort_values(["domain", "sample_order"]).reset_index(drop=True)
        frames[sp] = d
        n = max(1, int(np.ceil(len(d) / ROWS_PER_SHARD)))
        for i in range(n):
            part = d.iloc[i * ROWS_PER_SHARD:(i + 1) * ROWS_PER_SHARD]
            part.to_parquet(OUT / "data" / f"{sp}-{i:05d}-of-{n:05d}.parquet", index=False, row_group_size=10_000)
        print(f"{sp}: {len(d):,} rows in {n} shard(s)")
    allf = pd.concat(frames.values(), ignore_index=True)

    # ---------------- stats for README / figures
    stats["columns"] = list(allf.columns)
    stats["total"] = len(allf)
    stats["split"] = allf.split.value_counts().to_dict()
    stats["domain_split"] = allf.groupby(["domain", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    stats["sub_split"] = {f"{d}/{s}": v for (d, s), v in
                          allf.groupby(["domain", "sub_domain", "split"]).size().unstack(fill_value=0)
                          .to_dict(orient="index").items()}
    stats["source_domain"] = {f"{s}||{d}": int(n) for (s, d), n in allf.groupby(["source_dataset", "domain"]).size().items()}
    tok = allf.groupby(["domain", "sub_domain"]).prompt_tokens.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    stats["prompt_tokens_sub"] = {f"{d}/{s}": r.round(1).to_dict() for (d, s), r in tok.iterrows()}
    tokd = allf.groupby("domain").prompt_tokens.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    stats["prompt_tokens_domain"] = {d: r.round(1).to_dict() for d, r in tokd.iterrows()}
    rt = allf.groupby("domain").source_response_tokens.describe(percentiles=[0.25, 0.5, 0.75])
    stats["source_response_tokens_domain"] = {d: r.round(1).to_dict() for d, r in rt.iterrows()}
    stats["content_type"] = allf.groupby("domain").per_prompt_content_type.value_counts().unstack(fill_value=0).to_dict(orient="index")
    stats["length_band"] = allf.groupby("domain").prompt_length_band.value_counts(normalize=True).round(4).unstack(fill_value=0).to_dict(orient="index")
    stats["phrasing"] = allf.groupby("domain").phrasing.value_counts(normalize=True).round(4).unstack(fill_value=0).to_dict(orient="index")
    stats["format"] = allf.groupby("domain")[["has_latex", "has_code", "has_list", "has_table"]].mean().round(4).to_dict(orient="index")
    stats["near_copy_share"] = allf.groupby("domain").near_copy.mean().round(4).to_dict()
    stats["clusters_per_sub"] = allf.groupby(["domain", "sub_domain"]).topic_cluster.nunique().rename(lambda x: x).to_dict()
    stats["clusters_per_sub"] = {f"{d}/{s}": int(v) for (d, s), v in stats["clusters_per_sub"].items()}
    sci = allf[allf.domain == "science"]
    stats["science_tiers"] = sci.groupby("split").reserve_tier.value_counts().unstack(fill_value=0).to_dict(orient="index")
    stats["template_ids"] = allf[allf.template_id.notna()].groupby("sub_domain").template_id.value_counts().unstack(fill_value=0).to_dict(orient="index")
    meta = allf.meta.map(json.loads)

    def mlabel(mask, key):
        return meta[mask].map(lambda m: m.get(key)).value_counts().to_dict()
    stats["labels"] = {
        "math_source": mlabel(allf.domain == "math", "source"),
        "kodcode_subset": mlabel(allf.sub_domain == "kodcode", "subset"),
        "kodcode_difficulty": mlabel(allf.sub_domain == "kodcode", "gpt_difficulty"),
        "magicoder_lang": mlabel(allf.sub_domain == "magicoder", "lang"),
        "magpie_difficulty": mlabel(allf.source_dataset.str.startswith("Magpie"), "difficulty"),
        "sql_complexity": mlabel(allf.sub_domain == "sql", "sql_complexity"),
        "sql_style": mlabel(allf.sub_domain == "sql", "question_style"),
        "tikz_source": mlabel(allf.sub_domain == "tikz", "source"),
        "lean_split": mlabel(allf.sub_domain == "lean", "split"),
        "persona_question_source": mlabel(allf.domain == "persona_roleplay", "question_source"),
    }
    op = allf[allf.domain == "persona_roleplay"]
    stats["persona"] = {"rows": len(op), "characters": int(meta[op.index].map(lambda m: m.get("character_id")).nunique()),
                        "questions": int(meta[op.index].map(lambda m: m.get("question_id")).nunique())}
    sq = allf[allf.sub_domain == "sql"]
    stats["sql_databases"] = int(meta[sq.index].map(lambda m: m.get("db_id")).nunique())
    # pipeline stats carried over
    stats["p5"] = read_json(PROC / REL_VERSION / "p5_stats.json")
    stats["release_version"] = REL_VERSION
    if REL_VERSION != "v2":
        pbj = read_json(ROOT / REL_VERSION / f"check_{REL_VERSION}.json")
        stats["perfectblend"] = {"without": pbj["v2"], "final": pbj[REL_VERSION]}
    if (PROC / REL_VERSION / "formal_stats.json").exists():
        stats["formal"] = read_json(PROC / REL_VERSION / "formal_stats.json")
    fo = allf[allf.domain == "formal_structured"]
    if "task_type" in fo:
        stats["formal_task_split"] = {f"{s}/{t}": v for (s, t), v in fo.groupby(["sub_domain", "task_type"]).split
                                      .value_counts().unstack(fill_value=0).to_dict("index").items()}
        stats["formal_task_tokens"] = {f"{s}/{t}": float(v) for (s, t), v in
                                       fo.groupby(["sub_domain", "task_type"]).prompt_tokens.median().items()}
    tok = allf.prompt_tokens.sum()
    stats["prompt_token_share_domain"] = (allf.groupby("domain").prompt_tokens.sum() / tok).round(4).to_dict()
    stats["prompt_token_share_sub"] = {f"{d}/{s}": round(float(v / tok), 4) for (d, s), v in
                                       allf.groupby(["domain", "sub_domain"]).prompt_tokens.sum().items()}
    stats["row_share_sub"] = {f"{d}/{s}": round(float(v / len(allf)), 4) for (d, s), v in
                              allf.groupby(["domain", "sub_domain"]).size().items()}
    stats["p4"] = read_json(PROC / "v2" / "p4_stats.json")
    stats["dedup_minhash"] = read_json(PROC / "pool" / "dedup_stats.json")
    funnels = {}
    for f in sorted((PROC / "stage2").glob("*.funnel.json")):
        u = f.name.replace(".funnel.json", "")
        funnels[u] = {"stage2": read_json(f), "stage3": read_json(PROC / "stage3" / f"{u}.funnel.json", {}),
                      "rules": read_json(PROC / "stage3" / f"{u}.rules.json", {})}
    stats["funnels"] = funnels
    def keys_str(o):
        if isinstance(o, dict):
            return {str(k): keys_str(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [keys_str(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o
    write_json(OUT / "stats.json", keys_str(stats))
    print("stats written")


if __name__ == "__main__":
    main()
