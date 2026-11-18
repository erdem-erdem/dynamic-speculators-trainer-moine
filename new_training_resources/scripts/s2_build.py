"""Stage 2: per-source processing and prompt building (guide §5, §6).

Usage:
  python scripts/s2_build.py [unit ...] [--test N] [--force]
    --test N  : run on a seeded random sample of N raw rows per source, write to data/processed/test/stage2/
    --force   : rebuild even if the output exists (default: skip existing outputs -> resumable)

Each unit writes data/processed/stage2/{unit}.parquet with the output schema (guide §8, without split /
sample_order / prompt_tokens) plus helper columns starting with "_":
  _unit, _rule_text (text the E-rules / language ID look at), _e3_text (stored evidence for E3),
  _dedup_text (within-domain near-dup text), _xdedup_text (cross-domain near-dup text),
  _group (split group), _source / _lang / _trivial (sampling caps), _tier (0 normal, 1 reserve / low priority)
and a funnel {step: rows} in {unit}.funnel.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p, update_inventory, write_json  # noqa: E402
from loaders import load_raw  # noqa: E402
from textutils import (clean_text, count_tokens, foreign_letter_share, has_removed_script,  # noqa: E402
                       norm_key, snake, stable_hash)

import warnings  # noqa: E402
warnings.filterwarnings("ignore", "This pattern is interpreted")
CFG = load_config()
SEED = CFG["seed"]
TEST_N = None


class Funnel(dict):
    def log(self, step, df):
        self[step] = int(len(df))
        print(f"    {step:<45s} {len(df):>10,}")
        return df


def sample_test(df):
    if TEST_N and len(df) > TEST_N:
        return df.sample(TEST_N, random_state=SEED).sort_values("_row")
    return df


def src_meta(key):
    s = CFG["sources"][key]
    return s["hf_id"], s.get("license")


def finalize(df, *, unit, domain, src_key, sub_domain, user, system=None, content_type="none",
             response=None, e3=None, rule=None, dedup=None, xdedup=None, group=None, source=None,
             lang=None, trivial=None, tier=None, template_id=None, meta=None, subset=None,
             extra=None) -> pd.DataFrame:
    """Assemble the standard schema. All column args are Series aligned with df (or scalars)."""
    hf_id, lic = src_meta(src_key) if isinstance(src_key, str) else (None, None)
    n = len(df)

    def S(x, default=None):
        if x is None:
            return pd.Series([default] * n, index=df.index, dtype=object)
        if isinstance(x, pd.Series):
            return x
        return pd.Series([x] * n, index=df.index)

    src_key_s = S(src_key)
    sub_s = S(sub_domain)
    user_s = S(user).map(clean_text)
    sys_s = S(system).map(lambda x: clean_text(x) if isinstance(x, str) and x else None)
    out = pd.DataFrame(index=df.index)
    out["source_row_id"] = df["_row"].astype(str)
    out["id"] = domain + "-" + sub_s + "-" + src_key_s + "-" + out["source_row_id"]
    out["domain"] = domain
    out["sub_domain"] = sub_s
    out["source_dataset"] = src_key_s.map(lambda k: CFG["sources"][k]["hf_id"])
    out["source_subset"] = S(subset, "")
    out["messages"] = [
        ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": u}]
        for s, u in zip(sys_s, user_s)]
    out["prompt_text"] = [(s + "\n\n" + u) if s else u for s, u in zip(sys_s, user_s)]
    out["template_id"] = S(template_id).astype("Int64") if template_id is not None else pd.array([pd.NA] * n, dtype="Int64")
    out["per_prompt_content_type"] = S(content_type)
    out["source_response"] = S(response).map(lambda x: clean_text(x) if isinstance(x, str) else None)
    out["meta"] = S(meta, "{}")
    out["license"] = src_key_s.map(lambda k: CFG["sources"][k].get("license"))
    out["_unit"] = unit
    out["_rule_text"] = S(rule).map(clean_text) if rule is not None else user_s
    out["_e3_text"] = S(e3).map(lambda x: clean_text(x) if isinstance(x, str) else None) if e3 is not None else out["source_response"]
    out["_dedup_text"] = S(dedup).map(clean_text) if dedup is not None else out["prompt_text"]
    out["_xdedup_text"] = S(xdedup).map(clean_text) if xdedup is not None else out["_dedup_text"]
    out["_group"] = S(group).astype(str) if group is not None else out["id"]
    out["_source"] = S(source, "").astype(str)
    out["_lang"] = S(lang, "").astype(str)
    out["_trivial"] = S(trivial, False).astype(bool)
    out["_tier"] = S(tier, 0).astype(int)
    for k, v in (extra or {}).items():
        out[k] = S(v)
    out = out[out.prompt_text.str.len() > 0]
    return out.reset_index(drop=True)


def jmeta(df, cols, extra=None):
    recs = df[cols].to_dict("records")
    def conv(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating,)): return None if np.isnan(v) else float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        return v
    return pd.Series([json.dumps({k: conv(v) for k, v in {**r, **(extra or {})}.items()}, ensure_ascii=False,
                                 default=str) for r in recs], index=df.index)


def template_ids(ids: pd.Series) -> pd.Series:
    return ids.map(lambda s: stable_hash(s) % 3)


def assistant_of(msgs):
    try:
        for m in msgs:
            if m.get("role") == "assistant":
                return m.get("content")
    except TypeError:
        pass
    return None


# ============================================================================== builders
def build_magpie(f: Funnel):
    c = CFG["build"]["magpie"]
    drop = {x.lower() for x in c["drop_categories"]}
    parts = []
    for key in ["magpie_300k", "magpie_500k"]:
        d = sample_test(load_raw(key))
        d["_key"] = key
        f.log(f"{key}: raw", d)
        parts.append(d)
    a, b = parts
    seen = set(a.instruction.map(norm_key))
    b = b[~b.instruction.map(norm_key).isin(seen)]
    f.log("magpie_500k: new vs 300k (exact prompt)", b)
    d = pd.concat([a, b], ignore_index=True)
    f.log("union", d)
    d = f.log("language field == EN", d[d.language == "EN"])
    d = f.log("task_category not null", d[d.task_category.notna()])
    d = f.log("drop Math/Coding/Role playing", d[~d.task_category.str.lower().isin(drop)])
    d = f.log("input_quality in keep list", d[d.input_quality.str.lower().isin(c["keep_input_quality"])])
    if c["drop_llama_guard_unsafe"]:
        d = f.log("llama_guard_2 not unsafe", d[~d.llama_guard_2.fillna("").str.startswith("unsafe")])
    d = f.log(f"repeat_count <= {c['max_repeat_count']}", d[d.repeat_count.astype(int) <= c["max_repeat_count"]])
    tier = (d.min_neighbor_distance.fillna(1.0) < c["low_neighbor_distance"]).astype(int)
    print(f"    tier1 (min_neighbor_distance < {c['low_neighbor_distance']}): {tier.sum():,}")
    meta = jmeta(d, ["task_category", "other_task_category", "difficulty", "input_quality",
                     "min_neighbor_distance", "_key"])
    return finalize(d, unit="magpie", domain="general_chat", src_key=d._key,
                    sub_domain=d.task_category.map(snake), user=d.instruction, response=d.response,
                    tier=tier, meta=meta, source=d.task_category.map(snake))


def build_tulu_personas_if(f: Funnel):
    c = CFG["build"]["tulu_personas_if"]
    d = f.log("raw", sample_test(load_raw("tulu_personas_if")))
    d = f.log("drop multilingual-instruction rows", d[~d.prompt.str.contains(c["drop_multilingual_regex"], regex=True)])
    resp = d.messages.map(assistant_of)
    meta = jmeta(d, ["id", "constraints"])
    return finalize(d, unit="tulu_personas_if", domain="general_chat", src_key="tulu_personas_if",
                    sub_domain="tulu_persona_if", user=d.prompt, response=resp, meta=meta)


def build_numinamath(f: Funnel):
    c = CFG["build"]["numinamath"]
    d = f.log("raw", sample_test(load_raw("numinamath")))
    d = f.log("question_type == math-word-problem", d[d.question_type.isin(c["keep_question_type"])])
    for col in c["require_valid"]:
        d = f.log(f"{col} == Yes", d[d[col] == "Yes"])
    ans = d.answer.fillna("").str.strip()
    d = f.log("concrete answer", d[~ans.str.lower().isin(c["bad_answers"])])
    d = f.log("not hidden-MCQ (letter answer)", d[~d.answer.fillna("").str.match(c["mcq_letter_answer_regex"])])
    d = f.log("no missing-figure reference", d[~d.problem.str.contains(c["figure_regex"], regex=True)])
    pr = d.problem.fillna("").str.strip()
    d = f.log("not one-step arithmetic", d[~pr.str.match(c["trivial_arith_regex"])])
    d = f.log(f"problem >= {c['min_problem_chars']} chars", d[d.problem.str.strip().str.len() >= c["min_problem_chars"]])
    meta = jmeta(d, ["source", "problem_type", "question_type", "answer", "synthetic"])
    return finalize(d, unit="numinamath", domain="math", src_key="numinamath",
                    sub_domain=d.problem_type.map(snake), user=d.problem, response=d.solution,
                    source=d.source, meta=meta, subset="")


def build_magicoder_oss(f: Funnel):
    d = f.log("raw", sample_test(load_raw("magicoder_oss")))
    d = f.log("problem non-empty", d[d.problem.fillna("").str.strip().str.len() > 0])
    meta = jmeta(d, ["lang", "index", "raw_index"])
    return finalize(d, unit="magicoder_oss", domain="coding", src_key="magicoder_oss", sub_domain="magicoder",
                    user=d.problem, response=d.solution, content_type="seed_snippet",
                    lang=d.lang, source="magicoder", meta=meta)


def build_kodcode(f: Funnel):
    c = CFG["build"]["kodcode"]
    d = f.log("raw (train files; use_with_caution excluded)", sample_test(
        load_raw("kodcode", columns=["subset", "style", "question_id", "question", "solution", "gpt_difficulty",
                                     "gpt_pass_percentage", "benchmark_similarity", "test_info", "version"])))
    d = f.log(f"drop subsets {c['drop_subsets']}", d[~d.subset.isin(c["drop_subsets"])])
    if c["one_style_per_seed"]:
        d["_base"] = d.question_id.str.replace(r"_(I|C|OJ)$", "", regex=True)
        d = d.sort_values(["_base", "style"])
        d["_k"] = d.groupby("_base").cumcount()
        d["_n"] = d.groupby("_base")["style"].transform("size")
        pick = d["_base"].map(lambda s: stable_hash(s + "kc")) % d["_n"]
        d = f.log("one style per seed question (rotated)", d[d._k == pick])
    ctype = np.where(d["style"] == "complete", "function_signature",
                     np.where(d.subset.isin(["Docs", "Package"]), "library_docs", "none"))
    meta = jmeta(d, ["subset", "style", "question_id", "gpt_difficulty", "gpt_pass_percentage",
                     "benchmark_similarity", "version"])
    return finalize(d, unit="kodcode", domain="coding", src_key="kodcode", sub_domain="kodcode",
                    user=d.question, response=d.solution, content_type=pd.Series(ctype, index=d.index),
                    lang="python", source=d.subset + "|" + d.gpt_difficulty, subset=d.subset, meta=meta)


def build_tulu_personas_code(f: Funnel):
    d = f.log("raw", sample_test(load_raw("tulu_personas_code")))
    resp = d.messages.map(assistant_of)
    meta = jmeta(d, ["id"])
    return finalize(d, unit="tulu_personas_code", domain="coding", src_key="tulu_personas_code",
                    sub_domain="tulu_personas_code", user=d.prompt, response=resp, content_type="persona",
                    lang="python", source="tulu_personas_code", meta=meta)


def build_textbookreasoning(f: Funnel):
    c = CFG["build"]["textbookreasoning"]
    d = f.log("raw", sample_test(load_raw("textbookreasoning")))
    m = d[d.subject == "math"]
    if len(m) > c["math_subject_pool_max"]:
        m = m.sample(c["math_subject_pool_max"], random_state=SEED)
    d = f.log(f"math subject limited to a {c['math_subject_pool_max']:,} pool", pd.concat([d[d.subject != "math"], m]).sort_values("_row"))
    d = f.log("question non-empty", d[d.question.fillna("").str.strip().str.len() > 0])
    meta = jmeta(d, ["subject", "reference_answer"])
    return finalize(d, unit="textbookreasoning", domain="science", src_key="textbookreasoning",
                    sub_domain=d.subject.map(snake), user=d.question, response=d.answer,
                    e3=d.reference_answer, source=d.subject, meta=meta)


def build_opencharacter(f: Funnel):
    c = CFG["build"]["opencharacter"]
    d = f.log("raw (Synthetic-Dialogue)", sample_test(load_raw("opencharacter")))
    d = f.log("drop code-related questions", d[~d.question.str.contains(c["code_question_regex"], regex=True)])
    d = f.log("question/profile non-empty", d[(d.question.str.strip().str.len() > 0) & (d.character.str.strip().str.len() > 0)])
    # diversity caps: <= max_characters_per_question per question, <= max_per_character per character
    d = d.sample(frac=1.0, random_state=SEED)
    d["_qk"] = d.question.map(norm_key)
    qc, cc, keep = {}, {}, []
    for qk, ch in zip(d._qk, d.character_id):
        ok = qc.get(qk, 0) < c["max_characters_per_question"] and cc.get(ch, 0) < c["max_per_character"]
        if ok:
            qc[qk] = qc.get(qk, 0) + 1
            cc[ch] = cc.get(ch, 0) + 1
        keep.append(ok)
    d = f.log(f"<= {c['max_characters_per_question']} chars/question, <= {c['max_per_character']} pairs/char",
              d[np.array(keep)].sort_values("_row"))
    system = c["system_prefix"] + d.character.map(clean_text)
    meta = jmeta(d, ["question_id", "question_source", "character_id", "persona"])
    return finalize(d, unit="opencharacter", domain="persona_roleplay", src_key="opencharacter",
                    sub_domain="opencharacter", user=d.question, system=system, response=d.character_answer,
                    content_type="persona", rule=d.question, dedup=d.question, group=d._qk,
                    source=d.question_source, meta=meta, subset="Synthetic-Dialogue",
                    extra={"persona_profile": d.character.map(clean_text), "user_turn": d.question.map(clean_text)})


_TRIVIAL_SQL = re.compile(r"\bJOIN\b|\bWITH\b|\bUNION\b|\bINTERSECT\b|\bEXCEPT\b|\bGROUP\s+BY\b|SELECT[\s\S]*\bSELECT\b", re.I)


def build_synsql(f: Funnel):
    c = CFG["build"]["synsql"]
    cols = ["db_id", "sql_complexity", "question_style", "question", "external_knowledge", "sql", "_row"]
    d = f.log("raw", sample_test(load_raw("synsql", columns=cols)))
    tables = load_raw("synsql_tables")
    schema = dict(zip(tables.db_id, tables.schema))
    d["_schema"] = d.db_id.map(schema).fillna("")
    if c["drop_empty_schema"]:
        d = f.log("schema present", d[d._schema.str.strip().str.len() > 0])
    d = f.log("question non-empty", d[d.question.fillna("").str.strip().str.len() > 0])
    # diversity: per db, shuffle then round-robin over question_style; keep max_per_db
    d = d.sample(frac=1.0, random_state=SEED)
    d["_k"] = d.groupby(["db_id", "question_style"]).cumcount()
    d["_r"] = d.groupby("db_id").cumcount()
    d = d.sort_values(["db_id", "_k", "_r"])
    d = f.log(f"<= {c['max_per_db']} rows per db (style round-robin)", d[d.groupby("db_id").cumcount() < c["max_per_db"]].sort_values("_row"))
    # stored CoT as length evidence (informational), read only for the kept rows
    import pyarrow.parquet as pq
    cot = pq.read_table(p(CFG["paths"]["raw"]) / "synsql" / "data.parquet", columns=["cot"]).column("cot")
    d["_cot"] = [cot[int(i)].as_py() for i in d._row]
    trivial = ~d.sql.str.contains(_TRIVIAL_SQL)
    ek = d.external_knowledge.fillna("").map(clean_text)
    knowledge = ek.map(lambda x: f"\nExternal knowledge: {x}\n" if x else "")
    ids = "formal_structured-sql-synsql-" + d._row.astype(str)
    tid = template_ids(ids)
    tpl = CFG["templates"]["sql"]
    user = [tpl[t].format(schema=clean_text(s), knowledge=k, question=clean_text(q))
            for t, s, k, q in zip(tid, d._schema, knowledge, d.question)]
    meta = jmeta(d, ["db_id", "sql_complexity", "question_style", "sql"], None)
    return finalize(d, unit="synsql", domain="formal_structured", src_key="synsql", sub_domain="sql",
                    user=pd.Series(user, index=d.index), response=d._cot, content_type="schema",
                    rule=d.question, dedup=d.question + " " + d.sql, group=d.db_id, source=d.sql_complexity,
                    trivial=trivial, template_id=tid, meta=meta)


_THM_NAME = re.compile(r"^\s*theorem\s+\S+")


def build_lean_workbook(f: Funnel):
    c = CFG["build"]["lean_workbook"]
    d = f.log("raw (both splits)", sample_test(load_raw("lean_workbook")))
    d["formal_statement"] = d.formal_statement.map(clean_text)
    d = f.log("formal statement non-empty", d[d.formal_statement.str.len() > 0])
    d["_fkey"] = d.formal_statement.map(lambda s: norm_key(_THM_NAME.sub("theorem X", s)))
    d = f.log("exact dedup formal statement (name-normalized)", d.drop_duplicates("_fkey"))
    nl = d.natural_language_statement.fillna("").map(clean_text)
    bad_script = nl.map(has_removed_script) | (nl.map(foreign_letter_share) > CFG["clean"]["max_foreign_letter_share"])
    use_nl = (nl.str.len() > 0) & (nl.str.len() <= c["max_informal_chars"]) & ~bad_script
    print(f"    informal statement included: {use_nl.sum():,}")
    informal = [f"\nOriginal informal text (for reference): {s}\n" if u else "" for s, u in zip(nl, use_nl)]
    ids = "formal_structured-lean-lean_workbook-" + d._row.astype(str)
    tid = template_ids(ids)
    tpl = CFG["templates"]["lean"]
    user = [tpl[t].format(formal_statement=fs, informal=inf) for t, fs, inf in zip(tid, d.formal_statement, informal)]
    proof = d.proof.map(lambda x: "\n".join(x) if isinstance(x, (list, np.ndarray)) and len(x) else None)
    meta = jmeta(d.assign(informal_included=use_nl.values), ["split", "tags", "answer", "informal_included"])
    return finalize(d, unit="lean_workbook", domain="formal_structured", src_key="lean_workbook", sub_domain="lean",
                    user=pd.Series(user, index=d.index), response=proof, content_type="formal_statement",
                    rule=nl.where(nl.str.len() > 0, d.formal_statement), dedup=d._fkey,
                    xdedup=nl.where(nl.str.len() > 0, d._fkey), source="lean", subset=d.split,
                    template_id=tid, meta=meta)


def build_datikz_v4(f: Funnel):
    c = CFG["build"]["datikz_v4"]
    d = f.log("raw", sample_test(load_raw("datikz_v4")))
    d = f.log(f"drop sources {c['drop_sources']}", d[~d.source.isin(c["drop_sources"])])
    d["vlm_description"] = d.vlm_description.map(clean_text)
    d = f.log(f"description >= {c['min_description_words']} words",
              d[d.vlm_description.str.split().str.len() >= c["min_description_words"]])
    d["_ckey"] = d.tikz_code.map(norm_key)
    d = f.log("exact dedup code", d.drop_duplicates("_ckey"))
    d["_dkey"] = d.vlm_description.map(norm_key)
    d = f.log("exact dedup description", d.drop_duplicates("_dkey"))
    d["_code_tokens"] = count_tokens(d.tikz_code.tolist(), CFG["workers"])
    d = f.log(f"code >= {c['min_code_tokens']} tokens", d[d._code_tokens >= c["min_code_tokens"]])
    cap = d.caption.fillna("").map(clean_text)
    cap_ok = ~cap.map(has_removed_script) & (cap.map(foreign_letter_share) <= CFG["clean"]["max_foreign_letter_share"])
    capline = pd.Series([f"Original caption: {x}\n" if ok and len(x.split()) >= 3 else "" for x, ok in zip(cap, cap_ok)], index=cap.index)
    ids = "formal_structured-tikz-datikz_v4-" + d._row.astype(str)
    tid = template_ids(ids)
    tpl = CFG["templates"]["tikz"]
    user = [tpl[t].format(description=ds, caption=cl) for t, ds, cl in zip(tid, d.vlm_description, capline)]
    meta = jmeta(d, ["file_id", "source", "caption", "_code_tokens"])
    return finalize(d, unit="datikz_v4", domain="formal_structured", src_key="datikz_v4", sub_domain="tikz",
                    user=pd.Series(user, index=d.index), response=d.tikz_code, content_type="figure_description",
                    rule=d.vlm_description, dedup=d.vlm_description, source=d.source, template_id=tid, meta=meta)


BUILDERS = {
    "magpie": build_magpie, "tulu_personas_if": build_tulu_personas_if, "numinamath": build_numinamath,
    "magicoder_oss": build_magicoder_oss, "kodcode": build_kodcode, "tulu_personas_code": build_tulu_personas_code,
    "textbookreasoning": build_textbookreasoning, "opencharacter": build_opencharacter, "synsql": build_synsql,
    "lean_workbook": build_lean_workbook, "datikz_v4": build_datikz_v4,
}


def main():
    global TEST_N
    ap = argparse.ArgumentParser()
    ap.add_argument("units", nargs="*")
    ap.add_argument("--test", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    TEST_N = a.test
    base = p(CFG["paths"]["processed"]) / ("test" if TEST_N else "") / "stage2"
    base.mkdir(parents=True, exist_ok=True)
    for unit in a.units or BUILDERS:
        out = base / f"{unit}.parquet"
        if out.exists() and not a.force:
            print(f"[skip] {unit}")
            continue
        print(f"[build] {unit}")
        f = Funnel()
        df = BUILDERS[unit](f)
        f["stage2_out"] = int(len(df))
        df.to_parquet(out, index=False)
        write_json(base / f"{unit}.funnel.json", f)
        if not TEST_N:
            update_inventory(f"unit:{unit}", stage2_funnel=f)
        print(f"    -> {out} ({len(df):,} rows; sub_domains: {df.sub_domain.value_counts().to_dict()})")


if __name__ == "__main__":
    main()
