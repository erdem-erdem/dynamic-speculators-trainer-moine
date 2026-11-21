"""Data file for the dataset presentation page (claude.ai dashboard artifact).

Reads the released v4 parquet (release/data, byte-identical to the HF repo erdem-erdem/dyn-spec-train-1.4M-decontaminated),
release/stats.json (counts logged by the pipeline), the v2 cluster files and audit/v2/semdup_rates.csv, and writes one
JSON file {tables: {...}, meta: [...]}: every chart and number on the page is one of these tables.
Numbers stated only in the dataset card text (not logged in stats.json) are copied here with a `card §` reference.

Usage: ./run.sh scripts/release/dashboard_data.py  ->  release/dashboard/dataset_page.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ROOT, load_config, p  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
REL = ROOT / "release"
OUT = REL / "dashboard" / "dataset_page.json"
S = json.loads((REL / "stats.json").read_text())

DOMS = ["general_chat", "math", "coding", "science", "persona_roleplay", "formal_structured"]
NICE = {"general_chat": "General chat", "math": "Math", "coding": "Coding", "science": "Science",
        "persona_roleplay": "Persona role-play", "formal_structured": "Formal / structured"}
COLS = ["domain", "sub_domain", "split", "prompt_tokens", "source_response_tokens", "topic_cluster", "near_copy",
        "reserve_tier", "license", "source_dataset", "task_type", "schema_variant", "formal_category", "sample_order",
        "per_prompt_content_type", "phrasing", "has_latex", "has_code", "has_list", "has_table", "prompt_length_band"]


def r1(x):
    return round(float(x), 1)


def load():
    files = sorted((REL / "data").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)


def main():
    df = load()
    T: dict[str, list] = {}
    N = len(df)
    assert N == S["total"], (N, S["total"])
    tok_total = int(df.prompt_tokens.sum())

    # ---------- domains ----------
    rows = []
    for d in DOMS:
        g = df[df.domain == d]
        sp = g.split.value_counts()
        rows.append(dict(domain=d, label=NICE[d], train=int(sp.get("train", 0)), validation=int(sp.get("validation", 0)),
                         test=int(sp.get("test", 0)), total=len(g), sub_domains=int(g.sub_domain.nunique()),
                         row_share=r1(100 * len(g) / N), token_share=r1(100 * g.prompt_tokens.sum() / tok_total),
                         tokens_p10=int(g.prompt_tokens.quantile(.1)), tokens_p25=int(g.prompt_tokens.quantile(.25)),
                         tokens_median=int(g.prompt_tokens.median()), tokens_p75=int(g.prompt_tokens.quantile(.75)),
                         tokens_p90=int(g.prompt_tokens.quantile(.9)), tokens_mean=int(round(g.prompt_tokens.mean())),
                         response_median=int(g.source_response_tokens.dropna().median()),
                         near_copy_share=r1(100 * g.near_copy.mean()),
                         clusters=int(g.groupby("sub_domain").topic_cluster.nunique().sum())))
    T["domains"] = rows

    # ---------- sub-domains (+ topic evenness, pool vs final) ----------
    cl = pd.concat([pd.read_parquet(f).assign(key=f"{f.parent.name}/{f.stem}")
                    for f in sorted((PROC / "v2" / "clusters").glob("*/*.parquet"))], ignore_index=True)
    kk = cl.groupby("key").cluster_v2.nunique()

    def even(s, k):
        q = s.value_counts(normalize=True)
        return 100 * float(np.exp(-(q * np.log(q)).sum())) / k

    pool_even = {k: even(g.cluster_v2, kk[k]) for k, g in cl.groupby("key")}
    rows = []
    for (d, sd), g in df.groupby(["domain", "sub_domain"]):
        key = f"{d}/{sd}"
        sp = g.split.value_counts()
        rows.append(dict(key=key, domain=d, sub_domain=sd, train=int(sp.get("train", 0)),
                         validation=int(sp.get("validation", 0)), test=int(sp.get("test", 0)), total=len(g),
                         share=round(100 * len(g) / N, 2), tokens_median=int(g.prompt_tokens.median()),
                         token_share=round(100 * g.prompt_tokens.sum() / tok_total, 2),
                         clusters=int(kk.get(key, g.topic_cluster.nunique())),
                         evenness_pool=r1(pool_even[key]) if key in pool_even else None,
                         evenness_final=r1(even(g.topic_cluster, kk[key])) if key in kk else None))
    rows.sort(key=lambda r: (DOMS.index(r["domain"]), -r["total"]))
    T["subdomains"] = rows

    # ---------- prompt-length histogram (log2 bins, 4 per octave, 8..8192) ----------
    edges = 2 ** np.arange(3, 13.01, 0.25)
    rows = []
    for d in DOMS:
        x = df.loc[df.domain == d, "prompt_tokens"].clip(edges[0], edges[-1] - 1).to_numpy()
        h, _ = np.histogram(x, bins=edges)
        for i, c in enumerate(h):
            rows.append(dict(domain=d, lo=int(round(edges[i])), hi=int(round(edges[i + 1])),
                             share=round(100 * c / len(x), 3)))
    T["length_hist"] = rows

    bands = ["<32", "32-63", "64-127", "128-255", "256-511", "512-1023", "1024-2047", "2048+"]
    T["length_bands"] = [dict(domain=d, band=b, share=r1(100 * S["length_band"][d].get(b, 0))) for d in DOMS for b in bands]

    # ---------- sources ----------
    F = S["funnels"]
    fam = {  # family -> (stage2 key in funnels, display)
        "magpie": "Magpie-Llama-3.1-Pro", "tulu_personas_if": "tulu-3 personas-IF", "numinamath": "NuminaMath-1.5",
        "kodcode": "KodCode-V1", "magicoder_oss": "Magicoder-OSS-Instruct", "tulu_personas_code": "tulu-3 personas-code",
        "textbookreasoning": "TextbookReasoning", "opencharacter": "OpenCharacter", "synsql": "SynSQL-2.5M",
        "lean_workbook": "Lean Workbook", "datikz_v4": "DaTikZ-V4"}
    meta_src = [  # repo, family, short, revision (card §5), raw, used as, license
        ("Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered", "magpie", "Magpie 300K", "1a982eea", 300000, "general_chat (8 task categories)", "llama3.1"),
        ("Magpie-Align/Magpie-Llama-3.1-Pro-500K-Filtered", "magpie", "Magpie 500K", "d73d7ee7", 500000, "general_chat (rows not in 300K)", "llama3.1"),
        ("allenai/tulu-3-sft-personas-instruction-following", "tulu_personas_if", "tulu-3 personas-IF", "fe0c7d35", 29980, "general_chat / tulu_persona_if", "odc-by"),
        ("AI-MO/NuminaMath-1.5", "numinamath", "NuminaMath-1.5", "1b05109f", 896215, "math", "apache-2.0"),
        ("KodCode/KodCode-V1", "kodcode", "KodCode-V1", "97d81f06", 484097, "coding / kodcode", "cc-by-nc-4.0"),
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", "magicoder_oss", "Magicoder-OSS", "5f839b1f", 75197, "coding / magicoder", "mit"),
        ("allenai/tulu-3-sft-personas-code", "tulu_personas_code", "tulu-3 personas-code", "1412abe8", 34999, "coding / tulu_personas_code", "odc-by"),
        ("MegaScience/TextbookReasoning", "textbookreasoning", "TextbookReasoning", "ca7ecbec", 651840, "science (7 subjects)", "cc-by-nc-sa-4.0"),
        ("xywang1/OpenCharacter", "opencharacter", "OpenCharacter", "506769ad", 306140, "persona_roleplay", "apache-2.0"),
        ("seeklhy/SynSQL-2.5M", "synsql", "SynSQL-2.5M", "cca2c84c", 2544390, "formal / sql", "apache-2.0"),
        ("InternLM/Lean-Workbook", "lean_workbook", "Lean Workbook", "2e066e31", 140214, "formal / lean", "apache-2.0"),
        ("nllg/DaTikZ-V4", "datikz_v4", "DaTikZ-V4", "33734c83", 427753, "formal / tikz", "apache-2.0"),
    ]
    final_by_src = df.source_dataset.value_counts()
    dom_by_src = df.groupby("source_dataset").domain.first()
    rows = []
    for repo, f, short, rev, raw, used, lic in meta_src:
        st2 = F[f]["stage2"]["stage2_out"]
        st3 = list(F[f]["stage3"].values())[-1]
        rows.append(dict(source=repo, short=short, family=fam[f], domain=dom_by_src[repo], revision=rev, raw=raw,
                         family_after_construction=st2, family_after_cleaning=st3, final=int(final_by_src[repo]),
                         used_as=used, license=lic, kept_pct=round(100 * int(final_by_src[repo]) / raw, 1)))
    T["sources"] = rows

    # ---------- pipeline funnel (card §4; counts logged in stats / p5) ----------
    p5 = S["p5"]
    T["funnel"] = [
        dict(step=1, name="Sources", rows=sum(r["raw"] for r in rows), detail="12 public datasets (11 families) at pinned revisions, inspected field by field"),
        dict(step=2, name="Per-source construction", rows=2069079, detail="source-specific filters, within-source diversity caps, one common schema"),
        dict(step=3, name="Cleaning", rows=S["dedup_minhash"]["input"], detail="script filter, length bounds, harmful-intent regex, short-answer rules E1-E3"),
        dict(step=4, name="Duplicate removal", rows=S["dedup_minhash"]["output"], detail="exact + MinHash-LSH near-duplicates, within and across domains"),
        dict(step=5, name="Decontamination", rows=sum(p5[d]["after_external_exclusion"] for d in DOMS), detail="benchmark overlap (509 rows), open-perfectblend copies and two re-distributed sub-sources"),
        dict(step=6, name="Semantic layer", rows=1658875, detail="embeddings, topic clusters, true copies deleted, near-copies demoted (formal: removed)"),
        dict(step=7, name="Selection", rows=N, detail="per-domain targets, source / category caps, cluster round-robin"),
    ]
    T["stage_domain"] = [dict(domain=d, after_cleaning_dedup=p5[d]["v1_pool"], after_benchmarks=p5[d]["after_ood"],
                              after_perfectblend=p5[d]["after_external_exclusion"], after_copy_dedup=p5[d]["after_copy_dedup"],
                              candidates=p5[d]["after_opener_cap"], final=p5[d]["refined_total"]) for d in DOMS]

    # ---------- construction steps per source (stage 2) ----------
    rows = []
    for f, name in fam.items():
        for i, (k, v) in enumerate(F[f]["stage2"].items()):
            if k == "stage2_out":
                continue
            rows.append(dict(family=name, order=i, step=k, rows=int(v)))
    T["construction"] = rows

    # ---------- cleaning removals per source and rule ----------
    rows = []
    for f, name in fam.items():
        R = F[f]["rules"]
        st3 = F[f]["stage3"]
        rows.append(dict(family=name, into=st3["stage2_out"],
                         script=R.get("script_removed", 0) + R.get("script_mostly_greek_cyrillic", 0),
                         quality=R.get("quality_short", 0) + R.get("quality_long", 0) + R.get("quality_nontext", 0),
                         safety=R.get("safety"), E1=R.get("E1", 0), E2=R.get("E2", 0),
                         E3=R.get("E3", 0) if f != "textbookreasoning" else 0,
                         E3_reserve=R.get("E3", 0) if f == "textbookreasoning" else 0,
                         out=list(st3.values())[-1]))
    T["cleaning"] = rows

    # ---------- duplicate removal per domain ----------
    D = S["dedup_minhash"]

    def bydom(m, d):
        return sum(v for k, v in m.items() if k.split("/")[0] == d)
    T["dedup"] = [dict(domain=d, exact=bydom(D["exact_prompt_removed"], d), near_within=bydom(D["near_within_removed"], d),
                       cross_domain=bydom(D["near_cross_domain_removed"], d)) for d in DOMS]

    # ---------- benchmark decontamination ----------
    P4 = S["p4"]
    T["bench_method"] = [dict(check="Word 13-gram overlap", rows=P4["by_method"]["ngram"]),
                         dict(check="Embedding cosine ≥ 0.90", rows=P4["by_method"]["emb"]),
                         dict(check="KodCode benchmark_similarity ≥ 0.90", rows=P4["by_method"]["kodcode"])]
    bnice = {"HumanEval": "HumanEval", "kodcode_label": "KodCode label", "question": "MT-Bench", "gsm8k_test": "GSM8K test",
             "tool_call": "tool_call", "qa": "qa"}
    T["bench_by"] = sorted([dict(benchmark=bnice.get(k, k), rows=v) for k, v in P4["by_bench"].items()], key=lambda r: -r["rows"])

    # ---------- open-perfectblend ----------
    PB = S["perfectblend"]
    cls = [("exact", "Exact", "removed"), ("exact_loose", "Exact, punctuation ignored", "removed"),
           ("near_identical", "Near-identical", "removed"), ("very_similar", "Very similar", "kept"),
           ("related", "Related", "kept"), ("distinct", "Distinct", "kept")]
    T["pb_classes"] = [dict(cls=k, label=l, action=a, without=PB["without"]["cat"][k], final=PB["final"]["cat"][k]) for k, l, a in cls]
    T["pb_domain"] = [dict(domain=d, after_benchmarks=p5[d]["after_ood"],
                           whole_sources=sum(p5[d].get("dropped_source_m_source", {}).values()),
                           copies=p5[d]["dropped_perfectblend_copies"], after=p5[d]["after_external_exclusion"]) for d in DOMS]

    # ---------- semantic layer ----------
    sem = pd.read_csv(ROOT / "audit" / "v2" / "semdup_rates.csv")
    T["semdup"] = [dict(key=r.key, domain=r.key.split("/")[0], sub_domain=r.key.split("/")[1], rows=int(r.rows),
                        c085=r["0.85"], c090=r["0.9"], c093=r["0.93"], c095=r["0.95"], c097=r["0.97"]) for _, r in sem.iterrows()]
    T["copy_agreement"] = [  # card §10.2: share of nearest-neighbour pairs with cosine 0.95-0.97 that also share >= half their wording
        dict(source="tulu-3 personas-code", pct=1), dict(source="KodCode", pct=4), dict(source="Lean", pct=20),
        dict(source="TikZ", pct=21), dict(source="Science (range 24-31)", pct=27.5), dict(source="Math", pct=60)]
    rows = []
    for d in DOMS:
        q = p5[d]
        rows.append(dict(domain=d, after_step5=q["after_external_exclusion"],
                         copies_removed=q["after_external_exclusion"] - q["after_copy_dedup"],
                         opener_removed=q["after_copy_dedup"] - q["after_opener_cap"], candidates=q["after_opener_cap"],
                         final=q["refined_total"], near_copy_share=r1(100 * S["near_copy_share"][d])))
    T["semantic"] = rows

    # ---------- formal / structured ----------
    shows = {"write_query": ("schema, question", "reasoning, query, explanation"),
             "explain_query": ("schema, query", "clause-by-clause explanation"),
             "fix_query": ("schema, question, buggy query", "diagnosis, corrected query"),
             "rewrite_query": ("schema, query", "equivalent rewrite, comparison"),
             "write_question": ("schema, query", "the question(s) the query answers"),
             "prove": ("formal statement (+ informal)", "strategy, Lean proof, walkthrough"),
             "formalize": ("informal statement", "modelling choices, Lean statement"),
             "informal_proof": ("formal statement (+ informal)", "rigorous natural-language proof"),
             "explain_statement": ("formal statement", "restatement, hypotheses, truth check"),
             "draw": ("figure description (+ caption)", "plan, full document, explanation"),
             "modify_code": ("code + change request", "modified document, list of changes"),
             "refactor_code": ("code", "cleaner equivalent document"),
             "explain_code": ("code", "figure description, section-by-section")}
    fm = df[df.domain == "formal_structured"]
    rows = []
    for (sd, tt), g in fm.groupby(["sub_domain", "task_type"]):
        n_sd = (fm.sub_domain == sd).sum()
        rows.append(dict(key=f"{sd}/{tt}", sub_domain=sd, task_type=tt, rows=len(g), share=round(100 * len(g) / n_sd),
                         tokens_median=int(g.prompt_tokens.median()), shows=shows[tt][0], answer=shows[tt][1]))
    rows.sort(key=lambda r: (["sql", "lean", "tikz"].index(r["sub_domain"]), -r["rows"]))
    T["formal_tasks"] = rows
    rows = []
    for (sd, c), g in fm.groupby(["sub_domain", "formal_category"]):
        rows.append(dict(key=f"{sd}/{c}", sub_domain=sd, category=c, rows=len(g),
                         share=r1(100 * len(g) / (fm.sub_domain == sd).sum())))
    rows.sort(key=lambda r: (r["sub_domain"], -r["rows"]))
    T["formal_categories"] = rows
    sq = fm[fm.sub_domain == "sql"]
    T["sql_schema"] = [dict(variant=v, rows=len(g), tokens_median=int(g.prompt_tokens.median()))
                       for v, g in sq.groupby("schema_variant")]

    # ---------- phrasing & format ----------
    rows = []
    for d in DOMS:
        g = df[df.domain == d]
        ph = g.phrasing.value_counts(normalize=True)
        rows.append(dict(domain=d, question=r1(100 * ph.get("question", 0)), instruction=r1(100 * ph.get("instruction", 0)),
                         statement=r1(100 * ph.get("statement", 0)), statement_question=r1(100 * ph.get("statement+question", 0)),
                         latex=r1(100 * g.has_latex.mean()), code=r1(100 * g.has_code.mean()),
                         list=r1(100 * g.has_list.mean()), table=r1(100 * g.has_table.mean())))
    T["format"] = rows
    rows = []
    for (d, c), g in df.groupby(["domain", "per_prompt_content_type"]):
        rows.append(dict(key=f"{d}/{c}", domain=d, content_type=c, rows=len(g)))
    T["content_types"] = rows

    # ---------- source labels ----------
    L = S["labels"]
    lnice = {"math_source": "NuminaMath source (math)", "kodcode_subset": "KodCode subset",
             "kodcode_difficulty": "KodCode difficulty", "magicoder_lang": "Magicoder language",
             "magpie_difficulty": "Magpie difficulty", "sql_complexity": "SynSQL complexity",
             "sql_style": "SynSQL question style", "tikz_source": "DaTikZ-V4 source", "lean_split": "Lean Workbook split",
             "persona_question_source": "OpenCharacter question source"}
    rows = []
    for g, m in L.items():
        tot = sum(m.values())
        for k, v in sorted(m.items(), key=lambda kv: -kv[1]):
            rows.append(dict(key=f"{g}/{k}", group=lnice[g], value=k, rows=v, share=r1(100 * v / tot)))
    T["labels"] = rows

    # ---------- licenses ----------
    lic = df.license.value_counts()
    srcs = df.groupby("license").source_dataset.unique()
    T["licenses"] = [dict(license=k, rows=int(v), share=r1(100 * v / N),
                          commercial="no" if "nc" in k else "yes",
                          sources=", ".join(sorted(s.split("/")[1] for s in srcs[k]))) for k, v in lic.items()]

    # ---------- splits ----------
    T["holdout"] = [dict(domain=d, validation=p5[d]["holdout"]["validation"], test=p5[d]["holdout"]["test"],
                         removed_from_train=p5[d]["removed_as_holdout_neighbours"]) for d in DOMS]

    # ---------- selection targets (card §11) ----------
    how = {"general_chat": "all candidates", "math": "all candidates (≥ 300K required); source ≤ 30–35 %, sub-domain ≤ 45–55 %",
           "coding": "≈ 240K; all Magicoder + tulu-code, KodCode fills the rest (subset ≤ 20 %, 100 %-pass ≤ 12 %)",
           "science": "≈ 180K; strict rows first, then reserve tier 1",
           "persona_roleplay": "≈ 166K; ≤ 20 rows per character, characters spread over question groups",
           "formal_structured": "≈ 46–48K per sub-domain; near-copies removed; category caps"}
    T["selection"] = [dict(domain=d, candidates=p5[d]["after_opener_cap"], final=p5[d]["refined_total"],
                           kept_pct=r1(100 * p5[d]["refined_total"] / p5[d]["after_opener_cap"]), rule=how[d]) for d in DOMS]

    # ---------- facts (numbers quoted in sentences) ----------
    sci = S["science_tiers"]["train"]
    fx = dict(
        rows=N, train=int((df.split == "train").sum()), validation=int((df.split == "validation").sum()),
        test=int((df.split == "test").sum()), domains=df.domain.nunique(), sub_domains=int(df.groupby(["domain", "sub_domain"]).ngroups),
        sources=df.source_dataset.nunique(), raw_rows=T["funnel"][0]["rows"],
        kept_of_raw=round(100 * N / T["funnel"][0]["rows"], 1),
        median_tokens=int(df.prompt_tokens.median()), p10_tokens=int(df.prompt_tokens.quantile(.1)),
        p90_tokens=int(df.prompt_tokens.quantile(.9)), prompt_tokens_m=round(tok_total / 1e6, 1),
        topic_clusters=int(sum(r["clusters"] for r in T["subdomains"])),
        bench_flagged=P4["flagged_rows"], pb_removed_exact=PB["without"]["cat"]["exact"],
        pb_copies_removed=sum(p5[d]["dropped_perfectblend_copies"] for d in DOMS),
        pb_whole_sources=sum(sum(p5[d].get("dropped_source_m_source", {}).values()) for d in DOMS),
        orca_rows=p5["math"]["dropped_source_m_source"]["orca_math"], metamath_rows=p5["math"]["dropped_source_m_source"]["metamath"],
        pb_final_copies=sum(PB["final"]["cat"][k] for k in ("exact", "exact_loose", "near_identical")),
        pb_very_similar=PB["final"]["cat"]["very_similar"], pb_distinct_pct=round(100 * PB["final"]["cat"]["distinct"] / N, 1),
        science_reserve_pct=round(100 * sci["1"] / (sci["0"] + sci["1"]), 1), science_reserve_rows=sci["1"],
        science_reserve_e3=F["textbookreasoning"]["rules"]["E3"],
        roleplay_near_copy_pct=r1(100 * S["near_copy_share"]["persona_roleplay"]),
        math_near_copy_pct=r1(100 * S["near_copy_share"]["math"]),
        characters=S["persona"]["characters"], questions=S["persona"]["questions"], sql_databases=S["sql_databases"],
        formal_rows=int((df.domain == "formal_structured").sum()), formal_task_types=int(fm.task_type.nunique()),
        sql_row_pct=round(100 * len(sq) / N, 1),
        sql_token_pct=round(100 * sq.prompt_tokens.sum() / tok_total, 1),
        holdout_removed=sum(p5[d]["removed_as_holdout_neighbours"] for d in DOMS),
        nc_rows=int(df.license.str.contains("nc").sum()), nc_pct=round(100 * df.license.str.contains("nc").mean(), 1),
        commercial_rows=int((~df.license.str.contains("nc")).sum()),
        dedup_removed=S["dedup_minhash"]["input"] - S["dedup_minhash"]["output"],
        cleaning_removed=2069079 - S["dedup_minhash"]["input"],
        non_python_coding_pct=round(100 * (sum(L["magicoder_lang"].values()) - L["magicoder_lang"]["python"]) / int((df.domain == "coding").sum()), 1),
    )
    T["facts"] = [dict(key=k, value=v) for k, v in fx.items()]

    # ---------- examples (validation split, first rows in diversity order with a readable length) ----------
    full = pd.concat([pd.read_parquet(f, columns=["domain", "sub_domain", "task_type", "split", "sample_order", "prompt_text",
                                                   "persona_profile", "user_turn", "prompt_tokens", "schema_variant"])
                      for f in sorted((REL / "data").glob("validation-*.parquet"))], ignore_index=True)
    picks = [("general_chat", None, None), ("math", None, None), ("coding", "magicoder", None), ("science", None, None),
             ("persona_roleplay", None, None), ("formal_structured", "sql", "fix_query"),
             ("formal_structured", "lean", "formalize"), ("formal_structured", "tikz", "modify_code")]
    rows = []
    for d, sd, tt in picks:
        g = full[full.domain == d]
        if sd:
            g = g[g.sub_domain == sd]
        if tt:
            g = g[g.task_type == tt]
        if d == "persona_roleplay":
            g = g[g.user_turn.str.len().between(80, 300)]
        elif d == "formal_structured":
            g = g[g.prompt_tokens < 700]
        else:
            g = g[g.prompt_text.str.len().between(180, 520)]
        r = g.sort_values("sample_order").iloc[0]
        text = r.prompt_text if d != "persona_roleplay" else r.user_turn
        if d == "formal_structured" and len(text) > 1000:  # keep the instruction and the task-specific tail
            text = text[:520].rstrip() + "\n  [ … ]\n" + text[-480:].lstrip()
        cut = 1100 if d == "formal_structured" else 600
        rows.append(dict(id=f"ex{len(rows)}", domain=d, sub_domain=r.sub_domain, task_type=r.task_type if pd.notna(r.task_type) else "",
                         prompt_tokens=int(r.prompt_tokens),
                         system=(r.persona_profile[:420] + " …") if d == "persona_roleplay" else "",
                         text=text if len(text) <= cut else text[:cut].rstrip() + " …"))
    T["examples"] = rows

    code = Path(__file__).read_text()
    meta = [dict(label="dashboard_data.py", value=code, type="code", lang="python"),
            dict(label="Input", value="release/data/*.parquet (v4, = HF erdem-erdem/dyn-spec-train-1.4M-decontaminated), "
                                      "release/stats.json, data/processed/v2/clusters, audit/v2/semdup_rates.csv"),
            dict(label="Built", value=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(tables=T, meta=meta), ensure_ascii=False, separators=(",", ":")))
    print("wrote", OUT, OUT.stat().st_size, "bytes;", {k: len(v) for k, v in T.items()})


if __name__ == "__main__":
    main()
