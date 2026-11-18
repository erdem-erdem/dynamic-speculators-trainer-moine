"""Stage 5: REPORT.md and prompt_templates.md for an assembled mix (guide §15.5, §15.7).

Usage: python scripts/s5_report.py [--name default]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p, read_json  # noqa: E402

CFG = load_config()


def md(df: pd.DataFrame) -> str:
    return df.to_markdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="default")
    a = ap.parse_args()
    fin = p(CFG["paths"]["final"]) / a.name
    man = read_json(fin / "manifest.json")
    splits = {s: pd.read_parquet(fin / f"{s}.parquet") for s in ["train", "validation", "test"]}
    allf = pd.concat(splits.values())
    proc = p(CFG["paths"]["processed"])
    L = ["# REPORT — multi-domain English prompt dataset", "",
         f"Mix `{man['mix']}` → `data/final/{a.name}/` (scale {man['scale']}, seed {man['seed']}). "
         "Measurements below are from the pipeline outputs; see DECISIONS.md for every deviation and open item.", ""]

    # ---- final counts
    L += ["## 1. Final counts per (domain, sub_domain)", ""]
    ct = allf.groupby(["domain", "sub_domain", "split"]).size().unstack(fill_value=0)[["train", "validation", "test"]]
    ct["total"] = ct.sum(axis=1)
    tok = allf.groupby(["domain", "sub_domain"]).agg(
        prompt_tok_mean=("prompt_tokens", "mean"), prompt_tok_median=("prompt_tokens", "median"),
        resp_tok_mean=("source_response_tokens", "mean"), resp_tok_median=("source_response_tokens", "median"),
        content_type=("per_prompt_content_type", lambda s: ", ".join(sorted(set(s)))))
    t = ct.join(tok).round(0)
    L += [md(t), ""]
    dt = allf.groupby(["domain", "split"]).size().unstack(fill_value=0)[["train", "validation", "test"]]
    dt["total"] = dt.sum(axis=1)
    L += ["Per domain:", "", md(dt), "", f"**Total rows: {len(allf):,}**", ""]
    if man.get("shortfalls"):
        L += [f"Shortfalls (train target not reached): `{json.dumps(man['shortfalls'])}`", ""]
    L += [f"Leak check (MinHash, Jaccard ≥ {CFG['dedup']['threshold']} across splits): `{json.dumps(man['leak_check'])}`", ""]

    # ---- funnels per unit
    L += ["## 2. Funnel per source unit (rows after each filter)", ""]
    inv = read_json(ROOT / "inventory.json", {})
    for f in sorted((proc / "stage2").glob("*.funnel.json")):
        u = f.name.replace(".funnel.json", "")
        s2 = read_json(f)
        s3 = read_json(proc / "stage3" / f"{u}.funnel.json", {})
        rules = read_json(proc / "stage3" / f"{u}.rules.json", {})
        L += [f"### {u}", "", "| step | rows |", "|---|---:|"]
        L += [f"| {k} | {v:,} |" for k, v in s2.items()]
        L += [f"| {k} | {v:,} |" for k, v in s3.items() if k != "stage2_out"]
        if rules:
            L += ["", "Removed by rule: " + ", ".join(f"{k} {v:,}" for k, v in rules.items())]
        L += [""]

    # ---- dedup
    ds = read_json(proc / "pool" / "dedup_stats.json", {})
    L += ["## 3. Deduplication", "", f"Input {ds.get('input', 0):,} → output {ds.get('output', 0):,}.", ""]
    keys = ["exact_prompt_removed", "exact_dedup_text_removed", "near_within_removed", "near_cross_domain_removed"]
    subs = sorted(set().union(*[set(ds.get(k, {})) for k in keys] + [set(ds.get("per_sub_domain", {}))]))
    dd = pd.DataFrame({k: [ds.get(k, {}).get(s, 0) for s in subs] for k in keys + ["per_sub_domain"]}, index=subs)
    dd = dd.rename(columns={"per_sub_domain": "pool_after_dedup"})
    L += [md(dd), "", "Cross-domain examples: `audit/dedup_cross_domain_examples.jsonl`.", ""]

    # ---- label distributions
    L += ["## 4. Label distributions (all splits)", ""]
    for d, g in allf.groupby("domain"):
        vc = g.sub_domain.value_counts()
        L += [f"**{d}**: " + ", ".join(f"{k} {v:,} ({v / len(g):.1%})" for k, v in vc.items()), ""]
        if d in ("math", "formal_structured"):
            src = g.meta.map(lambda m: json.loads(m).get("source") or json.loads(m).get("sql_complexity"))
            vc2 = src.value_counts().head(12)
            L += [f"  {d} source/complexity: " + ", ".join(f"{k} {v:,}" for k, v in vc2.items()), ""]

    # ---- sample_order verification
    L += ["## 5. `sample_order` prefix check (sub_domain counts of the first N rows per domain)", ""]
    for sp, Ns in [("train", [1000, 4000, 10000]), ("validation", [500, 1000])]:
        df = splits[sp]
        for d, g in df.groupby("domain"):
            g = g.sort_values("sample_order")
            row = []
            for N in Ns:
                vc = g.head(N).sub_domain.value_counts()
                row.append(f"N={N}: " + ", ".join(f"{k} {v}" for k, v in vc.items()))
            L += [f"- {sp} / **{d}** — " + " | ".join(row)]
        L += [""]

    # ---- magpie distribution
    L += ["## 6. Magpie task_category distribution (guide §5.1 step 0)", ""]
    mdp = ROOT / "logs" / "magpie_distribution.md"
    if mdp.exists():
        L += [mdp.read_text(), "Also `audit/magpie_category_distribution.csv`.", ""]
    L += ["## 7. Unresolved items / limitations", "",
          "See DECISIONS.md (Open questions, Limitations). Key limitation: no generation, so response lengths are "
          "not measured; long outputs are enforced by evidence-based short-answer elimination (§7) and templates (§6).", ""]
    (ROOT / "REPORT.md").write_text("\n".join(L))
    print("REPORT.md written")

    # ---- prompt_templates.md
    T = ["# Prompt templates (formal_structured) and rendered examples", "",
         "Three phrasing variants per sub-domain, chosen by `template_id = blake2b(id) % 3`. All ask for plan/reasoning → "
         "artifact → explanation. Source content is inserted verbatim. Templates live in `config.yaml` (`templates`).", ""]
    for sd, key in [("sql", "sql"), ("lean", "lean"), ("tikz", "tikz")]:
        T += [f"## {sd}", ""]
        for i, tpl in enumerate(CFG["templates"][key]):
            T += [f"### variant {i}", "", "````text", tpl, "````", ""]
        ex = splits["train"][splits["train"].sub_domain == sd].sort_values("sample_order").head(5)
        T += [f"### five rendered examples ({sd})", ""]
        for _, r in ex.iterrows():
            txt = r.messages[-1]["content"]
            if len(txt) > 6000:
                txt = txt[:3000] + "\n…[truncated for this document]…\n" + txt[-2000:]
            T += [f"#### {r.id} (template {r.template_id})", "", "````text", txt, "````", ""]
    T += ["## persona_roleplay system message", "", "````text", CFG["build"]["opencharacter"]["system_prefix"] + "{character profile}", "````", ""]
    (ROOT / "prompt_templates.md").write_text("\n".join(T))
    print("prompt_templates.md written")


if __name__ == "__main__":
    main()
