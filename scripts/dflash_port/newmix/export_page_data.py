"""NEWMIX results page: datasets (JSON {rows, meta}) from output/dflash-lora/newmix/analysis/analysis.json.

    .venv/bin/python scripts/dflash_port/newmix/export_page_data.py

Writes output/dflash-lora/newmix/page_data/<name>.json; each file carries this script's text and the analysis
script's name in `meta`, so a reader of the page can see how every number was made. Metrics: τ = accepted length
per 16-token block incl. the bonus token; acceptance rate = (τ − 1) / 15; "all" = mean over domains (OOD: over
benchmarks); Δ and 95 % CI from a paired bootstrap stratified by domain (analysis.py).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "output/dflash-lora/newmix/analysis/analysis.json"
OUT = ROOT / "output/dflash-lora/newmix/page_data"
CODE = Path(__file__).read_text()

ARM_INFO = {  # label: (family, data, kind, rank, epochs)
    "base": ("NEWMIX", "—", "base", None, None),
    "24K static r64": ("NEWMIX", "NEWMIX 24K", "static", 64, 3),
    "24K generator r64": ("NEWMIX", "NEWMIX 24K", "generator", 64, 3),
    "102K static r64": ("NEWMIX", "NEWMIX 102K", "static", 64, 3),
    "102K generator r64": ("NEWMIX", "NEWMIX 102K", "generator", 64, 3),
    "Nemotron MIX24K static r32": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 24K", "static", 32, 3),
    "Nemotron MIX24K generator r32": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 24K", "generator", 32, 3),
    "Nemotron ABL24K static r64": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 24K", "static", 64, 2),
    "Nemotron ABL24K generator r64": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 24K", "generator", 64, 2),
    "Nemotron MIX100K static r512": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 100K", "static", 512, 3),
    "Nemotron MIX100K generator r64": ("Nemotron checkpoint on NEWMIX sets", "Nemotron 100K", "generator", 64, 3),
}
NEMO_INFO = {
    "base": ("—", "base", None, None),
    "MIX24K static r32 (3 ep)": ("Nemotron 24K", "static", 32, 3),
    "MIX24K generator r32 (3 ep)": ("Nemotron 24K", "generator", 32, 3),
    "ABL24K static r64 (2 ep)": ("Nemotron 24K", "static", 64, 2),
    "ABL24K generator r64 (2 ep)": ("Nemotron 24K", "generator", 64, 2),
    "MIX100K static r512 (3 ep)": ("Nemotron 100K", "static", 512, 3),
    "MIX100K generator r64 (3 ep)": ("Nemotron 100K", "generator", 64, 3),
}
SPLIT_NAME = {"validation": "validation", "test": "test", "ood": "OOD"}


def write(name, rows, title, notes):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "What", "value": notes},
            {"label": "Made by", "value": "scripts/dflash_port/newmix/analysis.py → export_page_data.py"},
            {"label": "export_page_data.py", "value": CODE, "type": "code", "lang": "python"}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, default=float))
    print(f"{name}: {len(rows)} rows ({title})")


def r4(x):
    return None if x is None else round(float(x), 4)


def main():
    a = json.loads(SRC.read_text())
    diffs = a["diffs"]
    summary, domains, ood, pairs = [], [], [], []

    def diff(key, scope="all"):
        d = diffs.get(key, {}).get(scope)
        return d

    # NEWMIX evaluation sets: NEWMIX runs, base, Nemotron checkpoints
    sources = [(lab, a["newmix"].get(lab, {})) for lab in a["newmix"]] + [(lab, a["xeval"][lab]) for lab in a["xeval"]]
    for label, splits in sources:
        fam, data, kind, rank, ep = ARM_INFO[label]
        for split, s in splits.items():
            d = diff(f"newmix/{split}/{label} − base") if label != "base" else None
            summary.append({"eval_sets": "NEWMIX", "family": fam, "arm": label, "data": data, "kind": kind, "rank": rank,
                            "epochs": ep, "split": SPLIT_NAME[split], "tau": r4(s["all"]["tau"]),
                            "rate": r4(s["all"]["rate"]), "full_acc": r4(s["all"]["full_acc"]),
                            "d_tau": r4(d and d["d_tau"]), "ci_lo": r4(d and d["ci_tau"][0]),
                            "ci_hi": r4(d and d["ci_tau"][1]), "rel_tau_pct": r4(d and d["rel_tau_pct"]),
                            "rel_rate_pct": r4(d and d["rel_rate_pct"])})
            for cat, c in s["categories"].items():
                dc = diff(f"newmix/{split}/{label} − base", cat) if label != "base" else None
                row = {"arm": label, "family": fam, "kind": kind, "split": SPLIT_NAME[split], "domain": cat,
                       "rows": c["rows"], "tau": r4(c["tau"]), "rate": r4(c["rate"]),
                       "d_tau": r4(dc and dc["d_tau"]), "ci_lo": r4(dc and dc["ci_tau"][0]),
                       "ci_hi": r4(dc and dc["ci_tau"][1]), "rel_rate_pct": r4(dc and dc["rel_rate_pct"])}
                (ood if split == "ood" else domains).append(row)
    # Nemotron runs on Nemotron's own sets
    for label, splits in a["nemotron"].items():
        data, kind, rank, ep = NEMO_INFO[label]
        for split, s in splits.items():
            d = diff(f"nemotron/{split}/{label} − base") if label != "base" else None
            summary.append({"eval_sets": "Nemotron", "family": "Nemotron (own sets)", "arm": label, "data": data,
                            "kind": kind, "rank": rank, "epochs": ep, "split": SPLIT_NAME[split],
                            "tau": r4(s["all"]["tau"]), "rate": r4(s["all"]["rate"]),
                            "full_acc": r4(s["all"]["full_acc"]), "d_tau": r4(d and d["d_tau"]),
                            "ci_lo": r4(d and d["ci_tau"][0]), "ci_hi": r4(d and d["ci_tau"][1]),
                            "rel_tau_pct": r4(d and d["rel_tau_pct"]), "rel_rate_pct": r4(d and d["rel_rate_pct"])})
            if split != "ood":
                for cat, c in s["categories"].items():
                    dc = diff(f"nemotron/{split}/{label} − base", cat) if label != "base" else None
                    domains.append({"arm": f"Nemotron {label}", "family": "Nemotron (own sets)", "kind": kind,
                                    "split": SPLIT_NAME[split], "domain": cat, "rows": c["rows"], "tau": r4(c["tau"]),
                                    "rate": r4(c["rate"]), "d_tau": r4(dc and dc["d_tau"]),
                                    "ci_lo": r4(dc and dc["ci_tau"][0]), "ci_hi": r4(dc and dc["ci_tau"][1]),
                                    "rel_rate_pct": r4(dc and dc["rel_rate_pct"])})
    # paired comparisons between arms
    for key, d in diffs.items():
        if " − base" in key:
            continue
        sets, split, name = key.split("/", 2)
        for scope, v in d.items():
            pairs.append({"comparison": name, "split": SPLIT_NAME[split], "scope": scope, "d_tau": r4(v["d_tau"]),
                          "ci_lo": r4(v["ci_tau"][0]), "ci_hi": r4(v["ci_tau"][1]),
                          "rel_rate_pct": r4(v["rel_rate_pct"])})
    # sub-domains (NEWMIX sets; base and NEWMIX runs)
    subs = []
    base_sub = {sp: a["newmix"]["base"][sp]["sub_domains"] for sp in ("validation", "test") if sp in a["newmix"]["base"]}
    for label, splits in a["newmix"].items():
        for split in ("validation", "test"):
            if split not in splits:
                continue
            for key, v in splits[split]["sub_domains"].items():
                dom, sub = key.split("/", 1)
                b = base_sub[split].get(key)
                subs.append({"arm": label, "split": split, "domain": dom, "sub_domain": sub, "rows": v["rows"],
                             "tau": r4(v["tau"]), "rate": r4(v["rate"]),
                             "d_tau": None if label == "base" or b is None else r4(v["tau"] - b["tau"])})
    tasks = []
    for label, splits in a["newmix"].items():
        for split in ("validation", "test"):
            if split not in splits:
                continue
            for key, v in splits[split]["task_types"].items():
                dom, task = key.split("/", 1)
                if dom != "formal":
                    continue
                tasks.append({"arm": label, "split": split, "task_type": task, "rows": v["rows"], "tau": r4(v["tau"])})
    # curves (validation during training)
    curves = []
    for label, c in a["curves"].items():
        if not c:
            continue
        pts = c["points"]
        last = max(p["update"] for p in pts) or 1
        fam = "Nemotron" if label.startswith("Nemotron") else "NEWMIX"
        t0 = pts[0]["tau"]
        for p in pts:
            curves.append({"run": label, "family": fam, "update": p["update"], "progress": r4(p["update"] / last),
                           "tau": r4(p["tau"]), "gain_pct": r4(100 * (p["tau"] - t0) / t0), "score": r4(p["score"])})
    loss = []
    for label, w in a["wandb"].items():
        if not w or "points" not in w:
            continue
        pts = w["points"]
        k = 25
        for i in range(0, len(pts)):
            win = [v for _, v in pts[max(0, i - k + 1): i + 1]]
            if i % 5 == 0:
                loss.append({"run": label, "step": pts[i][0], "loss_ma": r4(sum(win) / len(win))})
    # data
    data_rows = []
    for pool, doms in a["data"]["pools"].items():
        for dom, v in doms.items():
            data_rows.append({"pool": pool, "domain": dom, "rows": v["rows"], "tokens": v["tokens"],
                              "answer_tokens": v["answer_tokens"], "prompt_median": v["prompt_median"],
                              "answer_median": v["answer_median"], "answer_p90": v["answer_p90"],
                              "cap_rate": r4(v["cap_rate"]), "sub_domains": len(v["sub_domains"])})
    bins = a["data"]["answer_hist_bins"]
    hist = [{"domain": dom, "bin": f"{bins[i]}–{bins[i + 1] - 1}", "lo": bins[i], "count": n}
            for dom, counts in a["data"]["answer_hist"].items() for i, n in enumerate(counts)]
    # reading controls (GENDIAG controls.py on each generator's validation rows; queue_controls.sh)
    controls = []
    for size, run in (("24K", "24K generator r64"), ("102K", "102K generator r64")):
        p = ROOT / f"output/dflash-lora/newmix/controls/controls_{size.lower().replace('102k', '100k')}.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        wins = c.get("own_win_share", {})
        for variant, v in c["summary"].items():
            vs = v.get("vs_reference") or {}
            controls.append({"run": run, "variant": variant, "reference": v["reference"], "tau": r4(v["tau"]),
                             "d_tau": r4(vs.get("delta")), "ci_lo": r4(vs.get("lo")), "ci_hi": r4(vs.get("hi")),
                             "own_win_share": r4(wins.get(variant)), "rows": len(c["rows"]),
                             "pca_explained_1_4_16": [r4(c["pca"]["explained"][k - 1]) for k in (1, 4, 16)
                                                      if len(c["pca"]["explained"]) >= k]})
    if controls:
        write("controls", controls, "reading controls", "Reading controls on each generator's validation rows: τ with the row's own generated LoRA vs swapped / averaged / prompt-free variants (Δ vs the own LoRA, 95 % paired bootstrap CI; own_win_share = share of rows where the own LoRA gives higher τ). From scripts/dflash_port/gendiag/controls.py.")
    write("summary", summary, "headline τ per arm and set", "Category-mean τ and acceptance rate per arm, split and evaluation family, with Δ vs that family's base drafter (95 % paired bootstrap CI) and relative gains.")
    write("domains", domains, "per domain", "Per-domain τ, acceptance rate and Δ vs base (95 % CI) on validation / test.")
    write("ood", ood, "OOD v4 per benchmark", "Per-benchmark τ and Δ vs base on OOD v4 (1,010 rows, 12 benchmarks).")
    write("pairs", pairs, "paired comparisons", "Paired Δτ between arms (generator − static, 102K − 24K, NEWMIX − Nemotron checkpoints), 95 % CI.")
    write("subdomains", subs, "per sub-domain", "τ per sub-domain of the NEWMIX evaluation rows (≈ 11–17 rows each, so wide uncertainty) and Δ vs base.")
    write("tasks", tasks, "formal task types", "τ per formal task type (SQL / Lean / TikZ tasks) on NEWMIX rows.")
    write("curves", curves, "validation during training", "Validation τ (pooled over blocks) at each checkpoint during training; gain_pct relative to the first evaluation (update 0).")
    write("loss", loss, "train loss", "Training drafter loss (KL + D-PACE) from W&B, 25-update moving average.")
    write("data_pools", data_rows, "data per domain", "NEWMIX training pools per domain: rows, tokens, prompt / answer lengths (Qwen3-8B tokens), share of answers at the 4,096 cap.")
    write("answer_hist", hist, "answer lengths", "Distribution of Qwen3-8B answer lengths per domain in the 102K pool.")


if __name__ == "__main__":
    main()
