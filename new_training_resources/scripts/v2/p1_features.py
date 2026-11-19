"""v2 P1: cheap per-row features beside the v1 pool (CPU). The pool is only read.

Writes data/processed/v2/features/{domain}/{sub}.parquet, one row per pool id:
  source labels flattened from `meta`, length band, format markers, phrasing, template opener + its frequency.

Usage: ./run.sh scripts/v2/p1_features.py [--test 1000] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p, write_json  # noqa: E402

CFG = load_config()
POOL = p(CFG["paths"]["processed"]) / "pool"
OUT = p(CFG["paths"]["processed"]) / "v2" / "features"

# meta keys kept as labels; long free-text keys become a length only
META_KEEP = {
    "task_category", "other_task_category", "difficulty", "input_quality", "min_neighbor_distance",  # magpie
    "constraints",  # tulu IF
    "source", "problem_type", "question_type", "synthetic",  # numinamath / tikz source
    "lang",  # magicoder
    "subset", "style", "gpt_difficulty", "gpt_pass_percentage", "benchmark_similarity",  # kodcode
    "db_id", "sql_complexity", "question_style",  # sql
    "tags", "informal_included",  # lean
    "question_id", "question_source", "character_id",  # opencharacter
    "subject",  # science
}
META_LEN = {"caption", "answer", "sql", "reference_answer", "persona"}
LEN_BINS = [0, 32, 64, 128, 256, 512, 1024, 2048, 10**9]
LEN_LABELS = ["<32", "32-63", "64-127", "128-255", "256-511", "512-1023", "1024-2047", "2048+"]

RE_LATEX = re.compile(r"\$[^$\n]+\$|\\\(|\\\[|\\frac|\\sum|\\int|\\begin\{")
RE_CODE = re.compile(r"```|^(?: {4}|\t)\S", re.M)
RE_LIST = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.M)
RE_TABLE = re.compile(r"^\s*\|.*\|\s*$", re.M)
RE_WH = re.compile(r"^(?:what|why|how|when|where|who|which|whose|is|are|can|could|would|should|do|does|did|will)\b", re.I)
RE_IMP = re.compile(
    r"^(?:please\s+)?(?:write|create|generate|explain|describe|implement|design|develop|build|make|give|list|provide|"
    r"compose|draft|summari[sz]e|rewrite|edit|translate|compare|analy[sz]e|calculate|compute|find|solve|prove|show|"
    r"determine|evaluate|simplify|derive|let|given|suppose|consider|imagine|help|tell|suggest|plan|outline)\b", re.I)
RE_WORD = re.compile(r"[a-z]+|\d+|[^\sa-z\d]", re.I)


def opener(t: str, n: int = 6) -> str:
    toks = RE_WORD.findall(t.lower()[:300])
    toks = ["0" if x.isdigit() else x for x in toks]
    return " ".join(toks[:n])


def phrasing(t: str) -> str:
    s = t.strip()
    first = s.split("\n", 1)[0]
    if RE_WH.match(s) or first.rstrip().endswith("?"):
        return "question"
    if RE_IMP.match(s):
        return "instruction"
    if "?" in s:
        return "statement+question"
    return "statement"


def process(path: str, test: int | None, force: bool):
    path = Path(path)
    dom, sub = path.parent.name, path.stem
    out = OUT / dom / f"{sub}.parquet"
    if out.exists() and not force and not test:
        return dom, sub, None
    cols = ["id", "domain", "sub_domain", "_unit", "_source", "_tier", "_group", "_trivial", "_div_cluster", "_div_rank",
            "prompt_tokens", "source_response_tokens", "_dedup_text", "meta"]
    d = pd.read_parquet(path, columns=cols)
    if test:
        d = d.head(test)
    t0 = time.time()
    metas = d.meta.map(json.loads)
    f = d[[c for c in cols if c not in ("_dedup_text", "meta")]].copy()
    keys = sorted({k for m in metas.head(2000) for k in m})
    for k in keys:
        if k in META_KEEP:
            v = metas.map(lambda m, k=k: m.get(k))
            if v.map(lambda x: isinstance(x, (list, dict))).any():
                v = v.map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else x)
            f[f"m_{k}"] = v
        elif k in META_LEN:
            f[f"m_{k}_chars"] = metas.map(lambda m, k=k: len(str(m.get(k) or "")))
    txt = d._dedup_text.fillna("")
    f["len_band"] = pd.cut(d.prompt_tokens, LEN_BINS, labels=LEN_LABELS, right=False).astype(str)
    f["has_latex"] = txt.str.contains(RE_LATEX)
    f["has_code"] = txt.str.contains(RE_CODE)
    f["has_list"] = txt.str.contains(RE_LIST)
    f["has_table"] = txt.str.contains(RE_TABLE)
    f["phrasing"] = txt.map(phrasing)
    f["opener"] = txt.map(opener)
    vc = f.opener.value_counts()
    f["opener_count"] = f.opener.map(vc).astype(np.int32)
    f["opener_share"] = (f.opener_count / len(f)).astype(np.float32)
    if not test:
        out.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(out, index=False)
    top = vc.head(5)
    return dom, sub, {"rows": len(f), "secs": round(time.time() - t0, 1),
                      "label_cols": [c for c in f.columns if c.startswith("m_")],
                      "phrasing": f.phrasing.value_counts(normalize=True).round(3).to_dict(),
                      "has_latex": round(float(f.has_latex.mean()), 3), "has_code": round(float(f.has_code.mean()), 3),
                      "has_list": round(float(f.has_list.mean()), 3),
                      "len_band": f.len_band.value_counts(normalize=True).round(3).to_dict(),
                      "top_openers": {k: int(v) for k, v in top.items()},
                      "rows_with_opener_share_ge_1pct": int((f.opener_share >= 0.01).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    files = sorted(str(x) for x in POOL.glob("*/*.parquet"))
    with Pool(min(16, len(files))) as pool:
        res = pool.starmap(process, [(f, a.test, a.force) for f in files])
    stats = {}
    for dom, sub, s in res:
        if s is None:
            print(f"{dom}/{sub}: exists, skipped")
            continue
        stats[f"{dom}/{sub}"] = s
        print(f"{dom}/{sub}: rows {s['rows']:,} ({s['secs']}s) phrasing {s['phrasing']} latex {s['has_latex']} "
              f"code {s['has_code']} list {s['has_list']} opener>=1% rows {s['rows_with_opener_share_ge_1pct']:,}")
        print(f"    labels: {s['label_cols']}")
        print(f"    top openers: {s['top_openers']}")
    if not a.test and stats:
        write_json(p(CFG["paths"]["processed"]) / "v2" / "p1_stats.json", stats)


if __name__ == "__main__":
    main()
