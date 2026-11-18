"""Stage 1c (guide §5.1 step 0): Magpie task_category distribution, before and after dropping
the excluded categories, for 300K-Filtered and 500K-Filtered (+ 500K rows new vs 300K by prompt text).

Writes audit/magpie_category_distribution.csv and logs/magpie_distribution.md.
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, p  # noqa: E402

import pandas as pd  # noqa: E402

from loaders import load_raw  # noqa: E402


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s or "").lower().split())


def main() -> None:
    cfg = load_config()
    drop = {c.lower() for c in cfg.get("magpie", {}).get(
        "drop_categories", ["Math", "Coding & Debugging", "Role playing"])}
    cols = ["instruction", "task_category", "language", "input_quality"]
    a = load_raw("magpie_300k")[cols]
    b = load_raw("magpie_500k")[cols]
    seen = set(a.instruction.map(norm))
    b["new_vs_300k"] = ~b.instruction.map(norm).isin(seen)
    frames = {
        "300k_all": a,
        "300k_after_drop": a[~a.task_category.fillna("").str.lower().isin(drop)],
        "500k_all": b,
        "500k_after_drop": b[~b.task_category.fillna("").str.lower().isin(drop)],
    }
    frames["500k_after_drop_new_vs_300k"] = frames["500k_after_drop"][frames["500k_after_drop"].new_vs_300k]
    rows = []
    for name, df in frames.items():
        vc = df.task_category.fillna("<null>").value_counts()
        for cat, n in vc.items():
            rows.append({"set": name, "task_category": cat, "rows": int(n),
                         "share": round(n / len(df), 4),
                         "rows_lang_EN": int(((df.task_category.fillna("<null>") == cat)
                                              & (df.language == "EN")).sum())})
        rows.append({"set": name, "task_category": "__TOTAL__", "rows": len(df), "share": 1.0,
                     "rows_lang_EN": int((df.language == "EN").sum())})
    out = pd.DataFrame(rows)
    dest = p(cfg["paths"]["audit"]) / "magpie_category_distribution.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    piv = out.pivot_table(index="task_category", columns="set", values="rows", aggfunc="sum").fillna(0).astype(int)
    piv = piv[list(frames)].sort_values("300k_all", ascending=False)
    md = piv.to_markdown()
    (p("logs") / "magpie_distribution.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
