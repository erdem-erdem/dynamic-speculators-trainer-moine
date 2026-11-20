"""Release checks: PerfectBlend overlap categories for the pipeline without decontamination (v2) vs a decontaminated
version (default v3; `check_v3.py v4` for v4), source counts, split sizes, and that no id is in two splits.
Writes {ver}/check_{ver}.json; prints Markdown tables."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import p  # noqa: E402

M = pd.read_parquet(p("data/processed/perfectblend/pool_vs_pb.parquet"))
exact = M.exact_content | M.exact_prompt
loose = ~exact & (M.loose_content | M.loose_prompt)
near = ~exact & ~loose & (M.cos1 >= 0.95) & (M.jacc1.fillna(0) >= 0.5)
cat = np.select([exact, loose, near, M.cos1 >= 0.90, M.cos1 >= 0.85],
                ["exact", "exact_loose", "near_identical", "very_similar", "related"], "distinct")
M["cat"] = cat
CATS = ["exact", "exact_loose", "near_identical", "very_similar", "related", "distinct"]


def load(ver):
    fs = sorted(p(f"data/processed/{ver}/refined_pool").glob("*/*.parquet"))
    cols = ["id", "domain", "sub_domain", "_source"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    h = pd.read_parquet(p(f"data/processed/{ver}/holdout.parquet"), columns=["id", "split"])
    assert h.id.is_unique and h.id.isin(d.id).all()
    return d.merge(h, on="id", how="left").fillna({"split": "train"})


NEW = sys.argv[1] if len(sys.argv) > 1 else "v3"
out = {}
for ver in ("v2", NEW):
    d = load(ver).merge(M[["id", "cat"]], on="id", how="left")
    assert d.cat.notna().all() and d.id.is_unique
    out[ver] = {"rows": len(d), "by_split": d.split.value_counts().to_dict(),
                "by_domain": d.domain.value_counts().to_dict(),
                "cat": d.cat.value_counts().reindex(CATS, fill_value=0).to_dict(),
                "cat_by_domain": pd.crosstab(d.domain, d.cat).reindex(columns=CATS, fill_value=0).to_dict("index"),
                "math_sources": d[d.domain == "math"]._source.value_counts().to_dict(),
                "math_sub_domains": d[d.domain == "math"].sub_domain.value_counts().to_dict()}
v2, v3 = out["v2"], out[NEW]
print(f"| category | v2 | {NEW} |\n|---|---:|---:|")
for c in CATS:
    print(f"| {c} | {v2['cat'][c]:,} | {v3['cat'][c]:,} |")
print(f"| total | {v2['rows']:,} | {v3['rows']:,} |\n\n| domain | v2 | {NEW} |\n|---|---:|---:|")
for k in v2["by_domain"]:
    print(f"| {k} | {v2['by_domain'][k]:,} | {v3['by_domain'].get(k, 0):,} |")
print(f"\nmath sources v2 -> {NEW}")
for k in sorted(set(v2["math_sources"]) | set(v3["math_sources"]), key=lambda k: -v2["math_sources"].get(k, 0)):
    print(f"  {k}: {v2['math_sources'].get(k, 0):,} -> {v3['math_sources'].get(k, 0):,}")
print(f"\nmath sub-domains v2 -> {NEW}")
for k in v2["math_sub_domains"]:
    print(f"  {k}: {v2['math_sub_domains'][k]:,} -> {v3['math_sub_domains'].get(k, 0):,}")
print(f"\n{NEW} splits", v3["by_split"], f"\n{NEW} categories by domain", v3["cat_by_domain"])
Path(p(f"{NEW}/check_{NEW}.json")).write_text(json.dumps(out, indent=1, default=int))
