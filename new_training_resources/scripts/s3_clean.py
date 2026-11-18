"""Stage 3a: cleaning (guide §9 steps 1-5, §7): language, basic quality, safety, short-answer rules E1/E2/E3.

Usage: python scripts/s3_clean.py [unit ...] [--test] [--force]
Reads data/processed[/test]/stage2/{unit}.parquet, writes .../stage3/{unit}.parquet (+ .funnel.json, .rules.json),
and audit samples to audit/ (full runs only):
  audit/dropped_{rule}_{unit}.jsonl      50 random rows dropped per rule
  audit/kept_borderline_{unit}.jsonl     50 random kept rows with a short stored response but an open-ended prompt
  audit/dropped_{lang,safety,quality}_{unit}.jsonl
TextbookReasoning (D4): rows failing only E3 are kept as reserve (_tier 1 if they match `science_reserve_open`, else 2).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p, update_inventory, write_json  # noqa: E402
from textutils import count_chat_tokens, count_tokens, foreign_letter_share, has_removed_script  # noqa: E402

warnings.filterwarnings("ignore", "This pattern is interpreted")
CFG = load_config()
C = CFG["clean"]
SEED = CFG["seed"]

TEMPLATED = {"synsql", "lean_workbook", "datikz_v4"}

NO_ALPHA = {"numinamath", "magicoder_oss", "kodcode", "tulu_personas_code", "synsql", "lean_workbook", "datikz_v4"}
_OPT_LINE = re.compile(r"^\s*\(?[A-Ea-e][\)\.:]\s+.{1,80}$", re.M)
_SENT_END = re.compile(r"[.!?](\s|$)")


def any_match(series: pd.Series, patterns: list[str], skip=()) -> tuple[pd.Series, pd.Series]:
    """Return (matched bool, first matching pattern index or -1)."""
    hit = pd.Series(-1, index=series.index)
    for i, pat in enumerate(patterns):
        if i in skip:
            continue
        m = series.str.contains(pat, regex=True) & (hit < 0)
        hit[m] = i
    return hit >= 0, hit


def audit(df, mask, name, unit, extra_cols=()):
    sub = df[mask]
    if not len(sub):
        return
    sub = sub.sample(min(50, len(sub)), random_state=SEED)
    path = p(CFG["paths"]["audit"]) / f"{name}_{unit}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for _, r in sub.iterrows():
            rec = {"id": r["id"], "prompt": r["_rule_text"][:3000],
                   "stored_response": (r["source_response"] or "")[:1500] if r["source_response"] else None,
                   "e3_evidence": (r["_e3_text"] or "")[:500] if r["_e3_text"] else None}
            for c in extra_cols:
                v = r[c]
                rec[c] = v.item() if hasattr(v, "item") else v
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def clean_unit(unit: str, base: Path, is_test: bool) -> None:
    src = base / "stage2" / f"{unit}.parquet"
    df = pd.read_parquet(src)
    funnel, rules = {"stage2_out": len(df)}, {}
    print(f"[clean] {unit}: {len(df):,}")
    W = CFG["workers"]

    import time
    t0 = [time.time()]

    def log(step, d):
        funnel[step] = int(len(d))
        print(f"    {step:<45s} {len(d):>10,}   [{time.time() - t0[0]:.0f}s]")
        t0[0] = time.time()

    def tick(what):
        print(f"      .. {what} [{time.time() - t0[0]:.0f}s]")

    # --- language: script filter (user decision; sources treated as English, no language-ID)
    if C.get("script_filter", True):
        removed = df.prompt_text.map(has_removed_script)
        foreign = df._rule_text.map(foreign_letter_share) > C["max_foreign_letter_share"]
        rules.update({"script_removed": int(removed.sum()), "script_mostly_greek_cyrillic": int((foreign & ~removed).sum())})
        bad = removed | foreign
        if not is_test:
            audit(df, bad, "dropped_script", unit)
        df = df[~bad]
    log("script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic)", df)

    # --- basic quality
    df["prompt_tokens"] = count_chat_tokens(df.messages.map(list).tolist(), W)
    short = (df.prompt_tokens < C["min_prompt_tokens"]) & (unit not in TEMPLATED)
    long_ = df.prompt_tokens > C["max_prompt_tokens"]
    if unit in NO_ALPHA:
        nontext = pd.Series(False, index=df.index)
    else:
        t = df._rule_text.str.replace(r"\s", "", regex=True)
        alpha = t.str.count(r"[^\W\d_]") / t.str.len().clip(lower=1)
        nontext = alpha < C["min_alpha_ratio"]
    q = short | long_ | nontext
    rules.update({"quality_short": int(short.sum()), "quality_long": int(long_.sum()), "quality_nontext": int(nontext.sum())})
    if not is_test:
        audit(df, q, "dropped_quality", unit, ["prompt_tokens"])
    df = df[~q]
    log(f"quality ({C['min_prompt_tokens']}..{C['max_prompt_tokens']} tokens, text)", df)

    # --- safety
    if unit in C["safety_units"]:
        unsafe = df._rule_text.str.contains(C["safety_regex"], regex=True)
        rules["safety"] = int(unsafe.sum())
        if not is_test:
            audit(df, unsafe, "dropped_safety", unit)
        df = df[~unsafe]
        log("safety (harmful-intent regex)", df)

    # --- stored response tokens (informational + E3 evidence)
    resp = df.source_response.fillna("")
    df["source_response_tokens"] = pd.array(count_tokens(resp.tolist(), W), dtype="Int64")
    df.loc[resp.str.len() == 0, "source_response_tokens"] = pd.NA

    tick("response tokens")
    # --- short-answer rules
    which = C["short_answer_units"].get(unit, [])
    txt = df._rule_text
    e1 = e2 = e3 = pd.Series(False, index=df.index)
    if "E1" in which:
        e1, e1i = any_match(txt, C["E1"], C.get("rule_skip", {}).get(unit, {}).get("E1", []))
        df["_e1_pat"] = e1i
    if "E2" in which:
        e2, e2i = any_match(txt, C["E2"], C.get("rule_skip", {}).get(unit, {}).get("E2", []))
        opt = txt.map(lambda s: len(_OPT_LINE.findall(s))) >= C["E2_option_lines_min"]
        e2i[opt & ~e2] = 99
        e2 = e2 | opt
        df["_e2_pat"] = e2i
    openk, _ = any_match(txt, C["open_ended"])
    tick("E1/E2/open regex")
    ev = df._e3_text.fillna("")
    ev_tok = pd.Series(np.where(ev.str.len() < 400, count_tokens(ev.tolist(), W), 10**6), index=df.index)
    one_sentence = (ev.str.len() > 0) & (ev.map(lambda s: len(_SENT_END.findall(s))) <= 1) & ~ev.str.contains("\n") & (ev.str.split().str.len() <= 40)
    short_ev = (ev.str.len() > 0) & ((ev_tok <= C["e3_max_response_tokens"]) | one_sentence)
    tick("E3 evidence")
    if "E3" in which:
        e3 = short_ev & ~openk
    rules.update({"E1": int(e1.sum()), "E2": int((e2 & ~e1).sum()), "E3": int((e3 & ~e1 & ~e2).sum())})
    if not is_test:
        audit(df, e1, "dropped_E1", unit, ["_e1_pat"])
        audit(df, e2 & ~e1, "dropped_E2", unit, ["_e2_pat"])
        audit(df, e3 & ~e1 & ~e2, "dropped_E3", unit)
        audit(df, short_ev & openk & ~e1 & ~e2, "kept_borderline", unit)
    hard = e1 | e2
    if unit in C["e3_to_reserve_units"]:
        only_e3 = e3 & ~hard
        loosened = txt.str.contains(C["science_reserve_open"], regex=True)
        df.loc[only_e3, "_tier"] = np.where(loosened[only_e3], 1, 2)
        rules["E3_to_reserve_tier1"] = int((only_e3 & loosened).sum())
        rules["E3_to_reserve_tier2"] = int((only_e3 & ~loosened).sum())
        df = df[~hard]
    else:
        df = df[~(hard | e3)]
    log("short-answer rules (E1/E2/E3)", df)
    for k, v in rules.items():
        print(f"      {k}: {v:,}")

    out = base / "stage3" / f"{unit}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ["_e1_pat", "_e2_pat"] if c in df]).to_parquet(out, index=False)
    write_json(out.with_suffix(".funnel.json"), funnel)
    write_json(out.with_suffix(".rules.json"), rules)
    if not is_test:
        update_inventory(f"unit:{unit}", stage3_funnel=funnel, stage3_rules=rules)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units", nargs="*")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    base = p(CFG["paths"]["processed"]) / ("test" if a.test else "")
    units = a.units or sorted(x.stem for x in (base / "stage2").glob("*.parquet"))
    for u in units:
        if (base / "stage3" / f"{u}.parquet").exists() and not a.force:
            print(f"[skip] {u}")
            continue
        clean_unit(u, base, a.test)


if __name__ == "__main__":
    main()
