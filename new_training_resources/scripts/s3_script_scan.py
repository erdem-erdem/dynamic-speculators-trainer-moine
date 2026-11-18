"""Non-Latin script scan (replaces language-ID; user decision 2026-11-18: sources are treated as English).

Counts, per unit, rows whose prompt text contains characters from non-Latin scripts, and how much of the text
they make up. Report only — nothing is dropped here.

Usage: python scripts/s3_script_scan.py [--test]
Writes logs/script_scan.md, audit/script_scan_examples.jsonl (5 examples per unit x script).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

from common import load_config, p  # noqa: E402

SCRIPTS = {
    "cjk": r"぀-ヿ㐀-䶿一-鿿豈-﫿ｦ-ﾟ",
    "hangul": r"가-힯ᄀ-ᇿ",
    "cyrillic": r"Ѐ-ӿ",
    "arabic": r"؀-ۿݐ-ݿ",
    "hebrew": r"֐-׿",
    "devanagari_indic": r"ऀ-෿",
    "thai": r"฀-๿",
    "greek": r"Ͱ-Ͽ",   # often math symbols (alpha, pi) -> reported separately
}
RX = {k: re.compile(f"[{v}]") for k, v in SCRIPTS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    base = p(cfg["paths"]["processed"]) / ("test" if a.test else "") / "stage2"
    rows, examples = [], []
    for f in sorted(base.glob("*.parquet")):
        unit = f.stem
        d = pd.read_parquet(f, columns=["id", "prompt_text", "_rule_text"])
        txt = d.prompt_text
        L = txt.str.len().clip(lower=1)
        rec = {"unit": unit, "rows": len(d)}
        any_nonlatin = pd.Series(False, index=d.index)
        for name, rx in RX.items():
            n = txt.str.count(rx.pattern)
            has = n > 0
            heavy = (n / L) > 0.05
            rec[f"{name}"] = int(has.sum())
            rec[f"{name}>5%"] = int(heavy.sum())
            if name != "greek":
                any_nonlatin |= has
            for _, r in d[has].sample(min(5, int(has.sum())), random_state=cfg["seed"]).iterrows():
                m = rx.search(r.prompt_text)
                s = max(0, m.start() - 150)
                examples.append({"unit": unit, "script": name, "id": r.id,
                                 "context": r.prompt_text[s:m.start() + 150]})
        rec["any_non_latin_excl_greek"] = int(any_nonlatin.sum())
        rec["share"] = round(any_nonlatin.mean(), 4)
        rows.append(rec)
        print(rec)
    t = pd.DataFrame(rows).set_index("unit")
    out = p("logs") / ("script_scan_test.md" if a.test else "script_scan.md")
    out.write_text(t.to_markdown() + "\n")
    ex = p(cfg["paths"]["audit"]) / ("script_scan_examples_test.jsonl" if a.test else "script_scan_examples.jsonl")
    with open(ex, "w") as fh:
        for e in examples:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(t.to_markdown())


if __name__ == "__main__":
    main()
