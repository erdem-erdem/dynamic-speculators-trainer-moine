"""Stage 1b: inspect every raw source: schema, row count, 3 samples, value distributions.

Usage: python scripts/s1_inspect.py [key ...]
Writes logs/inspect/{key}.txt (human-readable) and row counts / columns into inventory.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, p, update_inventory  # noqa: E402

from loaders import load_raw  # noqa: E402

# Columns whose distinct-value distribution we print (if present).
CAT_COLS = [
    "task_category", "difficulty", "input_quality", "response_length", "other_task_category",
    "llama_guard_2", "language", "problem_type", "question_type", "source", "problem_is_valid",
    "solution_is_valid", "synthetic", "subset", "style", "version", "subject", "sql_complexity",
    "question_style", "sql_complexity_description", "split", "status", "gpt_difficulty",
    "data_source", "domain", "type", "origin",
]


def trunc(v, n=600):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + f" ...[+{len(s) - n} chars]"


def inspect(key: str) -> None:
    df = load_raw(key)
    out = [f"# {key}: {len(df):,} rows, {len(df.columns)} columns", ""]
    out.append("## dtypes")
    out += [f"  {c}: {t}" for c, t in df.dtypes.items()]
    out.append("\n## 3 sample rows")
    for i in [0, len(df) // 2, len(df) - 1]:
        out.append(f"--- row {i}")
        for c in df.columns:
            out.append(f"  [{c}] {trunc(df.iloc[i][c])}")
    out.append("\n## categorical distributions")
    dists = {}
    for c in df.columns:
        if c in CAT_COLS or (df[c].dtype == object and df[c].map(type).eq(str).all()
                             and df[c].nunique() <= 60):
            try:
                vc = df[c].astype(str).value_counts(dropna=False)
            except Exception:
                continue
            if len(vc) > 200:
                out.append(f"  {c}: {len(vc)} distinct (top 30 shown)")
                vc = vc.head(30)
            else:
                out.append(f"  {c}: {len(vc)} distinct")
            out += [f"      {k!r}: {v:,}" for k, v in vc.items()]
            dists[c] = {str(k): int(v) for k, v in vc.items()}
    # string length stats
    out.append("\n## string column char lengths (mean / p50 / p95 / empty)")
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda x: isinstance(x, str)).mean() > 0.9:
            L = df[c].fillna("").str.len()
            out.append(f"  {c}: {L.mean():.0f} / {L.median():.0f} / {L.quantile(.95):.0f} / {(L == 0).sum():,}")
    text = "\n".join(out)
    dest = p("logs/inspect") / f"{key}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    print(text[:4000])
    update_inventory(key, raw_rows=int(len(df)), columns=list(map(str, df.columns)))
    small = {k: v for k, v in dists.items() if len(v) <= 60}
    (p("logs/inspect") / f"{key}.dists.json").write_text(json.dumps(small, indent=1))


if __name__ == "__main__":
    cfg = load_config()
    keys = sys.argv[1:] or list(cfg["sources"])
    for k in keys:
        print("=" * 100)
        inspect(k)
