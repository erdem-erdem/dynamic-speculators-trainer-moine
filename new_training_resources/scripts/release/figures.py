"""Figures for the dataset card (release/figures/*.png). Reads release/stats.json + release/data + v2 clusters.

Colour: categorical slots 1-6 of the reference palette, in fixed order, one per domain (same in every figure).
Usage: ./run.sh scripts/release/figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
REL = ROOT / "release"
FIG = REL / "figures"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DOMS = ["general_chat", "math", "coding", "science", "persona_roleplay", "formal_structured"]
COL = dict(zip(DOMS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
NICE = {"general_chat": "General chat", "math": "Math", "coding": "Coding", "science": "Science",
        "persona_roleplay": "Persona role-play", "formal_structured": "Formal / structured"}

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def fmt(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}K" if n >= 1e3 else str(int(n))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def hbar(ax, labels, values, colors, label_fmt=fmt):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor=SURF, linewidth=2)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    vmax = max(values)
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, label_fmt(v), va="center", ha="left", color=INK2, fontsize=9)
    ax.set_xlim(0, vmax * 1.15)
    ax.tick_params(axis="y", length=0)


def main():
    S = json.loads((REL / "stats.json").read_text())
    data = pd.concat([pd.read_parquet(f, columns=["id", "domain", "sub_domain", "source_dataset", "prompt_tokens",
                                                  "topic_cluster", "meta"])
                      for f in sorted((REL / "data").glob("*.parquet"))], ignore_index=True)

    # 1. funnel
    p5 = S["p5"]
    stages = [("Raw rows read from 11 sources", 6_390_825),
              ("After source-specific filters", sum(f["stage2"]["stage2_out"] for f in S["funnels"].values())),
              ("After cleaning (script, quality, safety, short-answer)", S["dedup_minhash"]["input"]),
              ("After exact + MinHash near-duplicate removal", S["dedup_minhash"]["output"]),
              ("After OOD-benchmark overlap removal", sum(v["after_ood"] for v in p5.values())),
              ("After removing open-perfectblend copies (+ 2 copied math sources)",
               sum(v["after_external_exclusion"] for v in p5.values())),
              ("After meaning-and-wording copy removal", sum(v["after_copy_dedup"] for v in p5.values())),
              ("After repeated-opening cap", sum(v["after_opener_cap"] for v in p5.values())),
              ("After removing formal near-copies and repeats",
               sum(v.get("after_near_copy_drop", v["after_opener_cap"]) for v in p5.values())),
              ("Final dataset (quota-driven, diversity-first selection)", S["total"])]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    hbar(ax, [s for s, _ in stages], [v for _, v in stages], ["#2a78d6"] * (len(stages) - 1) + ["#0d4a8f"])
    ax.set_xscale("linear")
    ax.set_title("Rows remaining after each processing stage")
    ax.set_xlabel("rows")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    save(fig, "funnel.png")

    # 2. domains
    dc = data.domain.value_counts()
    fig, ax = plt.subplots(figsize=(8, 3))
    hbar(ax, [NICE[d] for d in DOMS], [int(dc[d]) for d in DOMS], [COL[d] for d in DOMS])
    ax.set_title("Rows per domain (train + validation + test)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    save(fig, "domains.png")

    # 3. sources
    sd = data.groupby(["source_dataset", "domain"]).size().reset_index(name="n").sort_values("n", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    hbar(ax, sd.source_dataset.tolist(), sd.n.tolist(), [COL[d] for d in sd.domain])
    ax.set_title("Rows per source dataset (colour = domain)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[d]) for d in DOMS]
    ax.legend(handles, [NICE[d] for d in DOMS], loc="lower right", frameon=False, fontsize=8.5)
    save(fig, "sources.png")

    # 4. sub-domains, small multiples
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, d in zip(axes.ravel(), DOMS):
        s = data[data.domain == d].sub_domain.value_counts()
        share = (s / s.sum() * 100)
        hbar(ax, share.index.tolist(), share.values.tolist(), [COL[d]] * len(share), lambda v: f"{v:.1f}%")
        ax.set_title(f"{NICE[d]} · {fmt(s.sum())}", fontsize=11)
        ax.set_xlabel("% of domain")
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle("Sub-domain mix inside each domain", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "subdomains.png")

    # 5. prompt length per sub-domain (median + IQR + p10-p90)
    rows = []
    for d in DOMS:
        for k, v in S["prompt_tokens_sub"].items():
            if k.split("/")[0] == d:
                rows.append((d, k.split("/")[1], v["10%"], v["25%"], v["50%"], v["75%"], v["90%"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9, 9))
    for i, (d, s, p10, p25, p50, p75, p90) in enumerate(rows):
        ax.plot([p10, p90], [i, i], color=COL[d], lw=1.2, alpha=0.6, solid_capstyle="round")
        ax.plot([p25, p75], [i, i], color=COL[d], lw=5, solid_capstyle="round")
        ax.plot([p50], [i], "o", ms=8, color=COL[d], mec=SURF, mew=2)
        ax.text(p90 * 1.08, i, f"{int(p50)}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [f"{s}" for _, s, *_ in rows], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("prompt tokens (Qwen3 tokenizer, chat template not applied; log scale)")
    ax.set_title("Prompt length per sub-domain\nmedian (dot, value) · interquartile range (thick) · 10th–90th percentile (thin)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=COL[d], lw=0, ms=8) for d in DOMS]
    ax.legend(handles, [NICE[d] for d in DOMS], loc="upper right", frameon=False, fontsize=8.5)
    save(fig, "prompt_length.png")

    # 6. raw vs final per source (log)
    raw = {"Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered + 500K-Filtered": 800_000,
           "allenai/tulu-3-sft-personas-instruction-following": 29_980, "AI-MO/NuminaMath-1.5": 896_215,
           "ise-uiuc/Magicoder-OSS-Instruct-75K": 75_197, "KodCode/KodCode-V1": 484_097,
           "allenai/tulu-3-sft-personas-code": 34_999, "MegaScience/TextbookReasoning": 651_840,
           "xywang1/OpenCharacter": 306_140, "seeklhy/SynSQL-2.5M": 2_544_390, "InternLM/Lean-Workbook": 140_214,
           "nllg/DaTikZ-V4": 427_753}
    src = data.source_dataset.where(~data.source_dataset.str.startswith("Magpie"),
                                    "Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered + 500K-Filtered")
    fin = src.value_counts()
    dom_of = data.assign(src=src).drop_duplicates("src").set_index("src").domain
    order = sorted(raw, key=lambda k: fin.get(k, 0))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, k in enumerate(order):
        c = COL[dom_of[k]]
        ax.plot([fin[k], raw[k]], [i, i], color=GRID, lw=3, zorder=1)
        ax.plot([raw[k]], [i], "o", ms=8, mfc=SURF, mec=c, mew=2, zorder=2)
        ax.plot([fin[k]], [i], "o", ms=8, color=c, mec=SURF, mew=2, zorder=3)
        ax.text(raw[k] * 1.25, i, f"{fin[k] / raw[k]:.0%} kept", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), order, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(1.5e4, 8e6)
    ax.grid(axis="y", visible=False)
    ax.set_title("Source size: raw rows (open circle) vs rows in the dataset (filled)")
    ax.set_xlabel("rows (log scale)")
    save(fig, "sources_raw_vs_final.png")

    # 7. topic evenness: cleaned pool vs final, per sub-domain
    cl = pd.concat([pd.read_parquet(f).assign(key=f"{f.parent.name}/{f.stem}")
                    for f in sorted((PROC / "v2" / "clusters").glob("*/*.parquet"))], ignore_index=True)
    k = cl.groupby("key").cluster_v2.nunique()

    def eff(s, kk):
        q = s.value_counts(normalize=True)
        return float(np.exp(-(q * np.log(q)).sum())) / kk
    data["key"] = data.domain + "/" + data.sub_domain
    rows = []
    for key, g in cl.groupby("key"):
        f = data[data.key == key]
        rows.append((key, eff(g.cluster_v2, k[key]), eff(f.topic_cluster, k[key])))
    rows.sort(key=lambda r: (DOMS.index(r[0].split("/")[0]), r[0]), reverse=True)
    fig, ax = plt.subplots(figsize=(9, 8.5))
    for i, (key, a, b) in enumerate(rows):
        c = COL[key.split("/")[0]]
        ax.plot([a * 100, b * 100], [i, i], color=GRID, lw=3, zorder=1)
        ax.plot([a * 100], [i], "o", ms=8, mfc=SURF, mec=c, mew=2, zorder=2)
        ax.plot([b * 100], [i], "o", ms=8, color=c, mec=SURF, mew=2, zorder=3)
    ax.set_yticks(range(len(rows)), [r[0].split("/")[1] for r in rows], fontsize=8.5)
    ax.set_xlabel("topic evenness = exp(entropy of cluster shares) / number of clusters (%)")
    ax.set_title("Topic evenness per sub-domain: cleaned pool (open) vs final dataset (filled)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=COL[d], lw=0, ms=8) for d in DOMS]
    ax.legend(handles, [NICE[d] for d in DOMS], loc="lower left", frameon=False, fontsize=8.5)
    save(fig, "topic_evenness.png")

    # 8. math sources: cleaned pool vs final
    pool = pd.concat([pd.read_parquet(f, columns=["meta"]) for f in sorted((PROC / "pool" / "math").glob("*.parquet"))])
    ps = pool.meta.map(lambda m: json.loads(m).get("source")).value_counts(normalize=True) * 100
    fs = pd.Series(S["labels"]["math_source"]).astype(float)
    fs = fs / fs.sum() * 100
    order = ps.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, s_ in enumerate(order):
        a, b = ps.get(s_, 0), fs.get(s_, 0)
        ax.plot([a, b], [i, i], color=GRID, lw=3, zorder=1)
        ax.plot([a], [i], "o", ms=8, mfc=SURF, mec=COL["math"], mew=2, zorder=2)
        ax.plot([b], [i], "o", ms=8, color=COL["math"], mec=SURF, mew=2, zorder=3)
        ax.text(max(a, b) + 0.8, i, f"{b:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("% of math rows")
    ax.set_title("NuminaMath source mix: cleaned pool (open) vs final (filled, value)")
    ax.grid(axis="y", visible=False)
    save(fig, "math_sources.png")
    fig_decontamination(S)
    fig_formal(S)


def fig_decontamination(S):
    """PerfectBlend overlap category per domain: before decontamination (same recipe without the step) vs final."""
    pb = S["perfectblend"]
    cats = ["exact", "exact_loose", "near_identical", "very_similar"]
    names = {"exact": "exact", "exact_loose": "exact (punct. ignored)", "near_identical": "near-identical",
             "very_similar": "very similar (kept)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, (ver, title) in zip(axes, [("without", "Without the decontamination step"), ("final", "Final dataset")]):
        cb = pb[ver]["cat_by_domain"]
        y = np.arange(len(DOMS))[::-1]
        for j, c in enumerate(cats):
            vals = [cb.get(d, {}).get(c, 0) / max(1, sum(cb.get(d, {}).values())) * 100 for d in DOMS]
            ax.barh(y + (1.5 - j) * 0.21, vals, height=0.19, color=["#0d4a8f", "#2a78d6", "#7fb0ea", "#cfd8e3"][j],
                    edgecolor=SURF, linewidth=1, label=names[c])
            for yi, v in zip(y, vals):
                if v >= 0.05:
                    ax.text(v + 0.3, yi + (1.5 - j) * 0.21, f"{v:.1f}%", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, [NICE[d] for d in DOMS])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("% of domain rows whose prompt matches an open-perfectblend prompt")
        ax.set_xlim(0, 30)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("Overlap with mlabonne/open-perfectblend, by match strength", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "decontamination.png")


def fig_formal(S):
    """Formal domain: task-type mix and content category mix per sub-domain (share of the sub-domain's rows)."""
    if "formal" not in S:
        return
    F = S["formal"]
    nice_t = {"write_query": "write query", "explain_query": "explain query", "fix_query": "fix buggy query",
              "rewrite_query": "rewrite query", "write_question": "write the question", "prove": "prove (Lean)",
              "formalize": "formalize statement", "explain_statement": "explain statement",
              "informal_proof": "informal proof", "draw": "draw from description", "modify_code": "modify code",
              "explain_code": "explain code", "refactor_code": "refactor code"}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
    green = COL["formal_structured"]
    for j, sub in enumerate(["sql", "lean", "tikz"]):
        for i, key in enumerate(["task_type", "category"]):
            ax = axes[i, j]
            v = pd.Series({k: x for k, x in F[key][sub].items() if x}).sort_values(ascending=False)
            share = v / v.sum() * 100
            labels = [nice_t.get(k, k.replace("_", " ")) for k in share.index]
            hbar(ax, labels, share.values.tolist(), [green if i == 0 else "#7fbf7f"] * len(share), lambda x: f"{x:.0f}%")
            ax.set_title(f"{sub.upper() if sub == 'sql' else sub.capitalize() if sub == 'lean' else 'TikZ'} · "
                         f"{'task type' if i == 0 else ('SQL feature' if sub == 'sql' else 'statement shape' if sub == 'lean' else 'figure type')}",
                         fontsize=11)
            ax.set_xlabel("% of sub-domain rows")
            ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle("Formal / structured: what the prompts ask for, and what they are about", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "formal_tasks.png")


if __name__ == "__main__":
    main()
