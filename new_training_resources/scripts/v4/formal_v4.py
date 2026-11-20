"""v4: rebuild the formal_structured domain (SQL, Lean 4, TikZ) of the v3 refined pool.

Steps (all knobs in v4/config_v4.yaml, prompt wording in v4/formal_templates.yaml):
  1. candidates: the v3 formal steps (OOD drop, open-perfectblend exclusion, copy dedup, opener cap), diversity order
     (cluster round-robin, quality) and near-copy detection, all reused from scripts/v2/p5_refine.py
  2. near-copies dropped (formal only); repeats dropped: same SQL text twice in a database, same Lean informal problem
     twice; TikZ code that needs external files dropped; SQL <= max_per_db questions per database
  3. category per row: SQL feature class, Lean statement shape, TikZ figure type (regex on the source content)
  4. holdout (1K + 1K per sub-domain, v3 neighbour rule), then capped greedy selection per sub-domain to target
  5. task type per row (deficit assignment to the configured shares; SQL: different tasks for the rows of one
     database), SQL schema variant (half full schema, half the tables the query uses + 1 distractor), prompt text
     from the templates, token counts
  6. writes data/processed/v4/refined_pool/ (formal rebuilt; other domains linked from v3) and v4/holdout.parquet

Usage: ./run.sh scripts/v4/formal_v4.py [--dry]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import p5_refine as P  # noqa: E402
from common import load_config, p, write_json  # noqa: E402
from loaders import load_raw  # noqa: E402
from textutils import clean_text, count_tokens, stable_hash  # noqa: E402

CFG = load_config()
C = yaml.safe_load(open(p("v4/config_v4.yaml")))["formal"]
T = yaml.safe_load(open(p("v4/formal_templates.yaml")))
PROC = p(CFG["paths"]["processed"])
V3, V4 = PROC / "v3", PROC / "v4"
SEED = CFG["seed"]
LEN_BINS = [0, 32, 64, 128, 256, 512, 1024, 2048, 10**9]
LEN_LABELS = ["<32", "32-63", "64-127", "128-255", "256-511", "512-1023", "1024-2047", "2048+"]


def log(m):
    print(m, flush=True)


def h(row_id: str, salt: str) -> int:
    return stable_hash(f"{SEED}:{row_id}:{salt}")


# ------------------------------------------------------------------ categories
def sql_category(q: str) -> str:
    u = q.upper()
    if re.search(r"\bOVER\s*\(", u):
        return "window"
    if re.match(r"\s*WITH\b", u):
        return "cte"
    if re.search(r"\(\s*SELECT\b", u):
        return "subquery"
    if re.search(r"\bCASE\b", u):
        return "case"
    nj = len(re.findall(r"\bJOIN\b", u))
    if nj >= 2:
        return "multi_join"
    if nj == 1:
        return "join"
    if re.search(r"\bGROUP BY\b|\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", u):
        return "aggregate"
    return "filter"


def lean_category(t: str) -> str:
    if re.search(r"\bf\s*:\s*[ℝℕℤℚℂ]\s*→", t):
        return "functional_equation"
    if re.search(r"∑|∏|Finset\.(sum|prod|range|Icc)|\b[a-z] \(n \+ 1\)", t):
        return "sequences_series"
    if re.search(r"∣|%|Nat\.Prime|Prime|gcd|lcm|ZMod|\bmod\b|≡|Int\.emod|Nat\.digits", t):
        return "number_theory"
    if re.search(r"Real\.(sin|cos|tan|log|exp|sqrt|pi|arctan)|√|Complex", t):
        return "trig_log_complex"
    if re.search(r"\bSet\b|⊆|∩|∪|Finset\.card|Function\.(Injective|Surjective|Bijective)", t):
        return "sets_functions"
    if re.search(r"≤|≥|<|>", t) and not re.search(r"↔|∃", t):
        return "inequality"
    return "equation_other"


def tikz_category(x: str) -> str:
    if "\\begin{axis" in x or ("\\addplot" in x and "pgfplots" in x):
        return "plot"
    if "\\begin{tikzcd" in x:
        return "commutative_diagram"
    if "circuitikz" in x:
        return "circuit"
    if "tdplot" in x or ("canvas is" in x and "3d" in x):
        return "3d"
    if re.search(r"child\s*\{|\\begin\{forest", x):
        return "tree"
    if re.search(r"\[state|automata|\\graph\b|graph\s*\{", x):
        return "graph_automaton"
    if re.search(r"circle|\barc\b|\\coordinate|angle", x):
        return "geometry"
    if re.search(r"rectangle|minimum width|text width|\\matrix|matrix of", x):
        return "boxes_flow_grid"
    return "other"


EXTERNAL = re.compile(r"\\addplot[^;]*table\s*(?:\[[^\]]*\])?\s*\{[^}]*\.(?:dat|csv|txt)\}|\\includegraphics|\\input\{"
                      r"|\\pgfplotstableread\{[^}]*\.")


# ------------------------------------------------------------------ SQL helpers
TABLE = re.compile(r'(?=CREATE TABLE )')
TNAME = re.compile(r'CREATE TABLE\s+"?([^"\s(]+)"?')


def trim_schema(schema: str, query: str, row_id: str, n_distractor: int):
    """Tables referenced by the query + n distractor tables (hash-chosen), in schema order. None if no shrink."""
    blocks = [b.strip() for b in TABLE.split(schema) if b.strip()]
    names = [(TNAME.match(b).group(1) if TNAME.match(b) else "") for b in blocks]
    used = [bool(n) and re.search(r"(?<![\w.])\"?" + re.escape(n) + r"\"?(?![\w])", query, re.I) is not None
            for n in names]
    if not any(used) or all(used):
        return None
    rest = [i for i, u in enumerate(used) if not u]
    rest.sort(key=lambda i: h(row_id, f"dist{i}"))
    keep = set(i for i, u in enumerate(used) if u) | set(rest[:n_distractor])
    if len(keep) == len(blocks):
        return None
    return "\n\n".join(b for i, b in enumerate(blocks) if i in keep)


def inject_bug(q: str, row_id: str):
    """Rule-based bug in a correct query; returns (buggy_query, rule) or None. The rule is hidden from the prompt."""
    rules = []
    if re.search(r"(?<![<>!=])>(?!=)", q):
        rules.append(("flip_comparison", lambda s: re.sub(r"(?<![<>!=])>(?!=)", "<", s, count=1)))
    if re.search(r">=", q):
        rules.append(("flip_comparison", lambda s: s.replace(">=", "<=", 1)))
    if re.search(r"\bDESC\b", q, re.I):
        rules.append(("order_direction", lambda s: re.sub(r"\bDESC\b", "ASC", s, count=1, flags=re.I)))
    if re.search(r"\bAVG\s*\(", q, re.I):
        rules.append(("wrong_aggregate", lambda s: re.sub(r"\bAVG\s*\(", "SUM(", s, count=1, flags=re.I)))
    if re.search(r"\bMAX\s*\(", q, re.I):
        rules.append(("wrong_aggregate", lambda s: re.sub(r"\bMAX\s*\(", "MIN(", s, count=1, flags=re.I)))
    if re.search(r"\bWHERE\b[^;]*?\sAND\s", q, re.I | re.S):
        rules.append(("and_or", lambda s: re.sub(r"\sAND\s", " OR ", s, count=1, flags=re.I)))
    if re.search(r"\bLEFT JOIN\b", q, re.I):
        rules.append(("join_type", lambda s: re.sub(r"\bLEFT JOIN\b", "JOIN", s, count=1, flags=re.I)))
    if re.search(r"\bJOIN\b", q, re.I) and not re.search(r"\bLEFT JOIN\b", q, re.I):
        rules.append(("join_type", lambda s: re.sub(r"\bJOIN\b", "LEFT JOIN", s, count=1, flags=re.I)))
    m = re.search(r"\bGROUP BY\b.*?(?=\bHAVING\b|\bORDER BY\b|\bLIMIT\b|;|\)|$)", q, re.I | re.S)
    if m and len(re.findall(r"\bGROUP BY\b", q, re.I)) == 1:
        rules.append(("missing_group_by", lambda s: re.sub(r"\bGROUP BY\b.*?(?=\bHAVING\b|\bORDER BY\b|\bLIMIT\b|;|\)|$)",
                                                           "", s, count=1, flags=re.I | re.S)))
    cols = re.findall(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", q)
    if cols:
        a, c = cols[h(row_id, "col") % len(cols)]
        bad = c[:-1] if c.endswith("s") else c + "s"
        rules.append(("unknown_column", lambda s: s.replace(f"{a}.{c}", f"{a}.{bad}", 1)))
    if re.search(r"\bDISTINCT\b", q, re.I):
        rules.append(("missing_distinct", lambda s: re.sub(r"\bDISTINCT\s+", "", s, count=1, flags=re.I)))
    rules = [(n, f) for n, f in rules]
    if not rules:
        return None
    order = sorted(range(len(rules)), key=lambda i: h(row_id, f"bug{i}"))
    for i in order:
        name, f = rules[i]
        out = f(q)
        if out.strip() != q.strip():
            return out, name
    return None


# ------------------------------------------------------------------ candidates
def candidates(G) -> pd.DataFrame:
    P.set_profile("v3")
    st = {}
    d = P.load_domain("formal_structured")
    st["v1_pool"] = len(d)
    flagged = set(pd.read_parquet(P.V2 / "bench_hits.parquet").query("flag").id)
    d = d[~d.id.isin(flagged)].reset_index(drop=True)
    st["after_ood"] = len(d)
    d = P.external_exclusion("formal_structured", d, st)
    st["after_external_exclusion"] = len(d)
    meta = d.meta.map(json.loads)
    d["_q"] = P.quality(d)
    lean = d.sub_domain == "lean"
    pq_ = C["lean"]["proof_known_quality"]
    d.loc[lean, "_q"] *= np.where(d.loc[lean, "source_response"].notna(), pq_[True], pq_[False])
    d = P.keep_best(d, P.copy_groups(d, G))
    st["after_copy_dedup"] = len(d)
    d = P.opener_cap(d, P.R["caps"]["opener_max_share"]).copy()
    st["after_opener_cap"] = len(d)
    d["_v1_div_rank"], d["_v1_group"] = d._div_rank, d._group
    d = d.reset_index(drop=True)
    d["_div_rank"], d["_soft_demoted"] = P.order_rows(d, G)
    st["near_copies"] = d.groupby("sub_domain")._soft_demoted.sum().to_dict()
    d = d[~d._soft_demoted].copy()
    st["after_near_copy_drop"] = d.sub_domain.value_counts().to_dict()
    return d, st


def attach_content(d: pd.DataFrame, st: dict) -> pd.DataFrame:
    meta = d.meta.map(json.loads)
    d["_row"] = d.id.str.rsplit("-", n=1).str[1].astype(int)
    # ---- SQL
    s = d.sub_domain == "sql"
    raw = load_raw("synsql", columns=["question", "external_knowledge", "_row"]).set_index("_row")
    tables = load_raw("synsql_tables")
    schema = dict(zip(tables.db_id, tables.schema))
    d.loc[s, "_question"] = d.loc[s, "_row"].map(raw.question).map(clean_text)
    d.loc[s, "_knowledge"] = d.loc[s, "_row"].map(raw.external_knowledge).fillna("").map(clean_text)
    d.loc[s, "_query"] = meta[s].map(lambda m: m["sql"]).str.strip()
    d.loc[s, "_schema"] = meta[s].map(lambda m: schema.get(m["db_id"], "")).map(clean_text)
    d.loc[s, "_db"] = meta[s].map(lambda m: m["db_id"])
    d.loc[s, "_style"] = meta[s].map(lambda m: m["question_style"])
    # ---- Lean
    lm = d.sub_domain == "lean"
    lw = load_raw("lean_workbook").set_index("_row")
    d.loc[lm, "_formal"] = d.loc[lm, "_row"].map(lw.formal_statement).map(clean_text)
    nl = d.loc[lm, "_row"].map(lw.natural_language_statement).fillna("").map(clean_text)
    inc = meta[lm].map(lambda m: bool(m.get("informal_included")))
    d.loc[lm, "_informal"] = nl.where(inc, "")
    # ---- TikZ
    tk = d.sub_domain == "tikz"
    d.loc[tk, "_description"] = d.loc[tk, "_dedup_text"]
    d.loc[tk, "_caption"] = d.loc[tk, "prompt_text"].str.extract(r"(Original caption: [^\n]*\n)", expand=False).fillna("")
    d.loc[tk, "_code"] = d.loc[tk, "source_response"].fillna("")
    d.loc[tk, "_code_tokens"] = meta[tk].map(lambda m: m.get("_code_tokens", 10**6)).astype(float)
    return d


def informal_contamination(d: pd.DataFrame) -> pd.Series:
    """Lean informal statements that are an exact copy of an open-perfectblend prompt or of a math-domain prompt."""
    from perfectblend_keys import loose_key, strict_key
    pb = pd.read_parquet(PROC / "perfectblend" / "pb_prompts.parquet", columns=["strict_key", "loose_key"])
    math = pd.concat([pd.read_parquet(f, columns=["_dedup_text"]) for f in (PROC / "pool" / "math").glob("*.parquet")])
    mk = set(math._dedup_text.map(strict_key))
    sk, lk = set(pb.strict_key), set(pb.loose_key)
    inf = d._informal.fillna("")
    has = inf.str.len() > 0
    k1, k2 = inf.map(strict_key), inf.map(loose_key)
    return has & (k1.isin(sk) | k2.isin(lk) | k1.isin(mk))


# ------------------------------------------------------------------ selection
def filters(d: pd.DataFrame, st: dict) -> pd.DataFrame:
    d = d.sort_values(["_tier", "_div_rank", "_rand"])
    out = []
    for sub, g in d.groupby("sub_domain", sort=False):
        n0 = len(g)
        if sub == "sql":
            g = g.assign(_category=g._query.map(sql_category))
            if C["sql"]["drop_duplicate_query"]:
                key = g._db + "||" + g._query.str.lower().str.split().str.join(" ")
                g = g[~key.duplicated()]
            st["sql_after_duplicate_query"] = len(g)
            g["_k"] = g.groupby(["_db", "_style"]).cumcount()
            g["_r"] = np.arange(len(g))
            g = g.sort_values(["_db", "_k", "_r"])
            g = g[g.groupby("_db").cumcount() < C["sql"]["max_per_db"]].sort_values("_r").drop(columns=["_k", "_r"])
            st["sql_after_per_db_cap"] = len(g)
        elif sub == "lean":
            g = g.assign(_category=g._formal.map(lean_category))
            if C["lean"]["drop_duplicate_informal"]:
                key = g._informal.str.lower().str.split().str.join(" ")
                g = g[(key == "") | ~key.duplicated()]
            st["lean_after_duplicate_informal"] = len(g)
        else:
            g = g.assign(_category=g._code.map(tikz_category))
            if C["tikz"]["drop_external_files"]:
                g = g[~g._code.str.contains(EXTERNAL)]
            st["tikz_after_external_files"] = len(g)
        log(f"  {sub}: {n0:,} -> {len(g):,} after filters")
        out.append(g)
    return pd.concat(out)


def select(d: pd.DataFrame, G, st: dict):
    from s4_assemble import sample_domain
    d = d.reset_index(drop=True)
    P.R["holdout"]["per_sub_domain"]["formal_structured"] = C["holdout"]
    h, near = P.pick_holdout(d, G, "formal_structured")
    st["holdout_neighbours_removed"] = d.loc[near].sub_domain.value_counts().to_dict()
    cand = d.drop(index=h.index.union(near))
    parts = []
    for sub in ["sql", "lean", "tikz"]:
        c = cand[cand.sub_domain == sub]
        hs = int((h.sub_domain == sub).sum())
        n, approx = P.parse_target(C[sub]["target"], len(c))
        target = n if C[sub]["target"] == "all" else max(0, n - hs)
        sel = P.select_train(c, target, approx, {"caps": C[sub]["caps"]}, None, sample_domain)
        parts.append(c.loc[sel].assign(split="train"))
        log(f"  {sub}: candidates {len(c):,} -> train {len(sel):,} + holdout {hs:,}")
    return pd.concat(parts + [h])


def assign_tasks(d: pd.DataFrame) -> pd.DataFrame:
    """Deficit assignment: each row (in diversity order) gets the eligible task furthest below its target share."""
    d = d.sort_values(["sub_domain", "split", "_tier", "_div_rank", "_rand"]).copy()
    max_code = C["tikz"]["max_code_tokens_in_prompt"]
    tasks = []
    for (sub, _), g in d.groupby(["sub_domain", "split"], sort=False):
        share = C[sub]["tasks"]
        names = list(share)
        cnt = dict.fromkeys(names, 0)
        used_db: dict = {}
        for i, (idx, r) in enumerate(zip(g.index, g.to_dict("records"))):
            elig = list(names)
            if sub == "sql":
                if r["_bug"] is None:
                    elig.remove("fix_query")
                done = used_db.get(r["_db"], set())
                # the rows of one database get different tasks (write_query, the original task, may repeat)
                elig = [t for t in elig if t not in done or t == "write_query"] or elig
            elif sub == "lean":
                if not r["_informal"] or r["_informal_bad"]:
                    elig.remove("formalize")
            else:
                if r["_code_tokens"] > max_code:
                    elig = ["draw"]
            tot = i + 1
            t = max(elig, key=lambda x: (share[x] * tot - cnt[x], -names.index(x)))
            cnt[t] += 1
            if sub == "sql":
                used_db.setdefault(r["_db"], set()).add(t)
            tasks.append((idx, t))
    d["task_type"] = pd.Series(dict(tasks))
    # SQL schema variant: half full, half trimmed, alternating inside each (split, task) in diversity order
    d["schema_variant"] = None
    s = d.sub_domain == "sql"
    for _, g in d[s].groupby(["split", "task_type"]):
        n_short, n_full = 0, 0
        for idx, ss in zip(g.index, g._short_schema):
            want_short = n_short <= n_full and ss is not None
            if want_short:
                n_short += 1
            else:
                n_full += 1
            d.at[idx, "schema_variant"] = "relevant_tables" if want_short else "full"
    return d


# ------------------------------------------------------------------ prompts
def render(r) -> tuple[str, str, str]:
    """(prompt text, template key, per_prompt_content_type)"""
    sub, task, rid = r["sub_domain"], r["task_type"], r["id"]
    S = T[sub]
    tt = S["tasks"][task]
    pick = lambda lst, salt: (h(rid, salt) % len(lst), lst[h(rid, salt) % len(lst)])  # noqa: E731
    ia, ask = pick(tt["ask"], "ask")
    il, lead = pick(tt["lead"], "lead")
    if sub == "sql":
        ii, intro = pick(S["intro"], "intro")
        schema = r["_short_schema"] if r["schema_variant"] == "relevant_tables" else r["_schema"]
        kn = S["knowledge"].format(knowledge=r["_knowledge"]) if r["_knowledge"] else ""
        query = r["_bug"][0] if task == "fix_query" else r["_query"]
        body = f"{intro}\n\n{schema}\n{kn}\n" + lead.format(question=r["_question"], query=query)
        ctype = "schema" if task == "write_query" else "schema+query"
    elif sub == "lean":
        ii, intro = pick(tt["intro"], "intro")
        show_inf = bool(r["_informal"]) and not r["_informal_bad"]
        if task == "formalize":
            body = f"{intro}\n\n" + lead.format(informal=r["_informal"])
            ctype = "informal_statement"
        else:
            inf = f"\nOriginal informal text (for reference): {r["_informal"]}\n" if show_inf and task != "explain_statement" else ""
            body = f"{intro}\n\n" + lead.format(formal_statement=r["_formal"], informal=inf).rstrip("\n")
            ctype = "formal_statement"
    else:
        ii, intro = pick(tt["intro"], "intro")
        if task == "draw":
            body = f"{intro}\n\n" + lead.format(description=r["_description"], caption=r["_caption"]).rstrip("\n")
            ctype = "figure_description"
        else:
            req = ""
            if task == "modify_code":
                pool = T["tikz_requests"].get(r["_category"], []) + T["tikz_requests"]["generic"]
                req = pool[h(rid, "req") % len(pool)]
            body = f"{intro}\n\n" + lead.format(code=r["_code"].strip(), request=req)
            ctype = "tikz_code"
    first = h(rid, "pos") % 3 == 0
    text = f"{ask}\n\n{body}" if first else f"{body}\n\n{ask}"
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, f"{task}/i{ii}-l{il}-a{ia}-{'askfirst' if first else 'asklast'}", ctype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    G = P.Graph()
    d, st = candidates(G)
    log(f"candidates without near-copies: {st['after_near_copy_drop']}  ({time.time() - t0:.0f}s)")
    d = attach_content(d, st)
    d["_informal_bad"] = False
    lm = d.sub_domain == "lean"
    d.loc[lm, "_informal_bad"] = informal_contamination(d[lm]).values
    st["lean_informal_hidden_contaminated"] = int(d._informal_bad.sum())
    d = filters(d, st)
    d = select(d, G, st)
    st["selected"] = d.groupby(["sub_domain", "split"]).size().unstack(fill_value=0).to_dict("index")
    s = d.sub_domain == "sql"
    d["_bug"] = None
    d.loc[s, "_bug"] = pd.Series([inject_bug(q, i) for q, i in zip(d.loc[s, "_query"], d.loc[s, "id"])],
                                 index=d.index[s], dtype=object)
    d["_short_schema"] = None
    d.loc[s, "_short_schema"] = pd.Series([trim_schema(sc, q, i, C["sql"]["distractor_tables"])
                                           for sc, q, i in zip(d.loc[s, "_schema"], d.loc[s, "_query"], d.loc[s, "id"])],
                                          index=d.index[s], dtype=object)
    st["sql_trimmable_share"] = round(float(d.loc[s, "_short_schema"].notna().mean()), 4)
    d = assign_tasks(d)
    out = [render(r) for r in d.to_dict("records")]
    d["prompt_text"] = [o[0] for o in out]
    d["template_key"] = [o[1] for o in out]
    d["per_prompt_content_type"] = [o[2] for o in out]
    d["template_id"] = d.template_key.str.extract(r"-a(\d)-", expand=False).astype(int)
    d["messages"] = [[{"role": "user", "content": t}] for t in d.prompt_text]
    d["prompt_tokens"] = count_tokens(d.prompt_text.tolist(), CFG["workers"])
    d["len_band"] = pd.cut(d.prompt_tokens, LEN_BINS, labels=LEN_LABELS, right=False).astype(str)
    d["formal_category"] = d._category
    d["fix_rule"] = d._bug.map(lambda b: b[1] if b else None).where(d.task_type == "fix_query")
    d["_soft_demoted"] = False
    d["_group"] = d.id
    s = d.sub_domain == "sql"
    # stats
    st["task_type"] = d.groupby(["sub_domain", "task_type"]).size().unstack(fill_value=0).to_dict("index")
    st["schema_variant"] = d[s].groupby(["task_type", "schema_variant"]).size().unstack(fill_value=0).to_dict("index")
    st["category"] = d.groupby(["sub_domain", "formal_category"]).size().unstack(fill_value=0).to_dict("index")
    st["fix_rule"] = d.fix_rule.value_counts().to_dict()
    st["prompt_tokens"] = d.groupby(["sub_domain"]).prompt_tokens.describe(percentiles=[.1, .5, .9]).round(0).to_dict("index")
    st["sql_tokens_by_variant"] = d[s].groupby("schema_variant").prompt_tokens.median().to_dict()
    st["lean_proof_known"] = round(float(d[d.sub_domain == "lean"].source_response.notna().mean()), 4)
    st["total"] = len(d)
    st["secs"] = round(time.time() - t0)
    log(json.dumps({k: st[k] for k in ("selected", "task_type", "sql_trimmable_share", "sql_tokens_by_variant")},
                   default=str))
    if a.dry:
        write_json(V4 / "formal_stats_dry.json", st) if V4.exists() else None
        return
    # write the v4 refined pool: formal rebuilt, other domains linked from v3
    pool_cols = list(pd.read_parquet(next((V3 / "refined_pool" / "formal_structured").glob("*.parquet"))).columns)
    extra = ["task_type", "schema_variant", "template_key", "formal_category", "fix_rule"]
    for dom_dir in (V3 / "refined_pool").iterdir():
        dst = V4 / "refined_pool" / dom_dir.name
        if dom_dir.name == "formal_structured":
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in dom_dir.glob("*.parquet"):
            if (dst / f.name).exists() or (dst / f.name).is_symlink():
                (dst / f.name).unlink()
            os.symlink(f.resolve(), dst / f.name)
    fd = V4 / "refined_pool" / "formal_structured"
    fd.mkdir(parents=True, exist_ok=True)
    for f in fd.glob("*.parquet"):
        f.unlink()
    for sub, g in d.groupby("sub_domain"):
        g[[c for c in pool_cols if c in g] + extra].to_parquet(fd / f"{sub}.parquet", index=False)
    hold3 = pd.read_parquet(V3 / "holdout.parquet")
    hf = d[d.split != "train"]
    hold = pd.concat([hold3[hold3.domain != "formal_structured"],
                      hf.assign(_group=hf.id)[["id", "_group", "split", "domain", "sub_domain"]]])
    hold.to_parquet(V4 / "holdout.parquet", index=False)
    write_json(V4 / "formal_stats.json", st)
    # pipeline stats in the v3 p5_stats format (other domains unchanged), for the release funnel
    p5 = json.loads((V3 / "p5_stats.json").read_text())
    f = p5["formal_structured"]
    f.update({k: st[k] for k in ("after_ood", "after_external_exclusion", "after_copy_dedup", "after_opener_cap")})
    f["near_copies_dropped"] = int(sum(st["near_copies"].values()))
    f["after_near_copy_drop"] = int(sum(st["after_near_copy_drop"].values()))
    f["holdout"] = {"validation": 3000, "test": 3000}
    f["removed_as_holdout_neighbours"] = int(sum(st["holdout_neighbours_removed"].values()))
    f["train"] = int((d.split == "train").sum())
    f["refined_total"] = len(d)
    f["train_by_sub_domain"] = d[d.split == "train"].sub_domain.value_counts().to_dict()
    f["v4_formal"] = True
    write_json(V4 / "p5_stats.json", p5)
    log(f"written {len(d):,} formal rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
