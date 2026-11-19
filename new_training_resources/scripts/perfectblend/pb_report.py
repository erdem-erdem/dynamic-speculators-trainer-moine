"""Report: overlap of the v1 pool and the v2 refined pool with mlabonne/open-perfectblend.

Reads data/processed/perfectblend/{pb_prompts,pool_vs_pb,pb_vs_pool}.parquet (pb_compare.py) and writes
audit/perfectblend/REPORT.md, figures/*.png, examples.md, tables/*.csv.

Match categories for each of our rows (first that applies):
  exact          normalised text (lower-case, whitespace collapsed) equal to a PB prompt, on the content or full prompt
  exact_loose    equal after removing everything but letters and digits (punctuation / formatting differences)
  near_identical nearest PB prompt has cosine >= 0.95 AND word-3-gram Jaccard >= 0.5 (our copy rule)
  very_similar   cosine >= 0.90 (same task or topic, different wording)
  related        0.85 <= cosine < 0.90
  distinct       cosine < 0.85

Usage: ./run.sh scripts/perfectblend/pb_report.py
"""
from __future__ import annotations

import glob
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
IN = PROC / "perfectblend"
AUD = p(CFG["paths"]["audit"]) / "perfectblend"
FIG = AUD / "figures"
CATS = ["exact", "exact_loose", "near_identical", "very_similar", "related", "distinct"]
CAT_NICE = {"exact": "exact", "exact_loose": "exact (ignoring punctuation)", "near_identical": "near-identical",
            "very_similar": "very similar (cos ≥ 0.90)", "related": "related (0.85–0.90)", "distinct": "distinct (< 0.85)"}
# sequential, one hue (strong overlap = dark), neutral for distinct
CAT_COL = {"exact": "#0d366b", "exact_loose": "#1f5aa6", "near_identical": "#2a78d6", "very_similar": "#7fb0ea",
           "related": "#c4dbf6", "distinct": "#e9e8e4"}
DOMS = ["general_chat", "math", "coding", "science", "persona_roleplay", "formal_structured"]
NICE = {"general_chat": "General chat", "math": "Math", "coding": "Coding", "science": "Science",
        "persona_roleplay": "Persona role-play", "formal_structured": "Formal / structured"}
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PB_SHORT = {"meta-math/MetaMathQA": "MetaMathQA", "openbmb/UltraInteract_sft": "UltraInteract",
            "mlabonne/ultrachat_200k_sft": "UltraChat-200k", "HuggingFaceH4/orca-math-word-problems-200k": "Orca-Math-200k",
            "HuggingFaceH4/ultrafeedback_binarized": "UltraFeedback", "theblackcat102/evol-codealpaca-v1": "Evol-CodeAlpaca",
            "Post-training-Data-Flywheel/AutoIF-instruct-61k": "AutoIF-61k",
            "mlabonne/lmsys-arena-human-preference-55k-sharegpt": "LMSYS-Arena-55k"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def md(df):
    return df.to_markdown()


def pct(a, b):
    return f"{100 * a / b:.2f} %" if b else "–"


def main():
    pb = pd.read_parquet(IN / "pb_prompts.parquet")
    pv = pd.read_parquet(IN / "pool_vs_pb.parquet")
    pbv = pd.read_parquet(IN / "pb_vs_pool.parquet")
    v2 = set(pd.concat([pd.read_parquet(f, columns=["id"]) for f in glob.glob(str(p(CFG["paths"]["final"]) / "refined_pool" / "*.parquet"))]).id)
    pv["in_v2"] = pv.id.isin(v2)
    exact = pv.exact_content | pv.exact_prompt
    loose = (pv.loose_content | pv.loose_prompt) & ~exact
    near = (pv.cos1 >= 0.95) & (pv.jacc1.fillna(0) >= 0.5)
    cat = np.select([exact, loose, near, pv.cos1 >= 0.90, pv.cos1 >= 0.85], CATS[:5], "distinct")
    pv["category"] = pd.Categorical(cat, CATS)
    pv["pb_source"] = pb.source.values[np.where(pv.exact_pb_idx >= 0, pv.exact_pb_idx, pv.pb_idx1)]
    pools = {"v1 pool": pv, "v2 refined pool": pv[pv.in_v2]}
    AUD.mkdir(parents=True, exist_ok=True)
    (AUD / "tables").mkdir(exist_ok=True)
    L = ["# Overlap with mlabonne/open-perfectblend", "",
         "Our prompt pools compared with [mlabonne/open-perfectblend](https://huggingface.co/datasets/mlabonne/open-perfectblend) "
         f"@ `af60f3c1` (1,420,909 conversations, {pb.strict_key.nunique():,} distinct first prompts). "
         "Scripts: `scripts/perfectblend/pb_compare.py`, `pb_report.py`. Measured, not estimated.", ""]

    # ---------------- headline
    head = {}
    for name, d in pools.items():
        c = d.category.value_counts().reindex(CATS)
        head[name] = c
    H = pd.DataFrame(head)
    Hp = H.copy()
    for col in H:
        Hp[col] = [f"{n:,} ({pct(n, H[col].sum())})" for n in H[col]]
    Hp.index = [CAT_NICE[c] for c in Hp.index]
    Hp.loc["**rows**"] = [f"{int(H[c].sum()):,}" for c in H]
    L += ["## 1. Headline", "",
          "Each of our rows gets the strongest category that applies (definitions at the end).", "", md(Hp), ""]
    strong = ["exact", "exact_loose", "near_identical"]
    for name, d in pools.items():
        n = int(d.category.isin(strong).sum())
        L += [f"- **{name}:** {n:,} rows ({pct(n, len(d))}) are exact or near-identical copies of a PerfectBlend prompt; "
              f"{int((d.category == 'very_similar').sum()):,} more are very similar (same task, other wording)."]
    L += [""]

    # ---------------- by domain
    L += ["## 2. By domain", ""]
    rows = []
    for name, d in pools.items():
        g = d.groupby("domain").category.value_counts().unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
        g["rows"] = g.sum(axis=1)
        g.insert(0, "pool", name)
        rows.append(g.reset_index())
    T = pd.concat(rows)
    T.to_csv(AUD / "tables" / "by_domain.csv", index=False)
    show = T.copy()
    for c in ["exact", "exact_loose", "near_identical", "very_similar"]:
        show[c] = [f"{a:,} ({pct(a, r)})" for a, r in zip(T[c], T.rows)]
    L += [md(show.set_index(["pool", "domain"])[["rows", "exact", "exact_loose", "near_identical", "very_similar"]]), ""]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, (name, d) in zip(axes, pools.items()):
        g = d.groupby("domain").category.value_counts(normalize=True).unstack(fill_value=0).reindex(DOMS)[CATS] * 100
        left = np.zeros(len(g))
        y = np.arange(len(g))[::-1]
        for c in CATS:
            ax.barh(y, g[c].values, left=left, color=CAT_COL[c], height=0.62, edgecolor=SURF, linewidth=1.5,
                    label=CAT_NICE[c])
            left += g[c].values
        strong_share = g[strong].sum(axis=1).values
        for yi, v in zip(y, strong_share):
            ax.text(101, yi, f"{v:.1f}% copies", va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(y, [NICE[x] for x in g.index])
        ax.set_xlim(0, 118)
        ax.set_xlabel("% of rows")
        ax.set_title(f"{name} ({len(d):,} rows)")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.18), ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("How our rows match PerfectBlend, per domain", x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "by_domain.png")

    # ---------------- math by NuminaMath source
    mm = pd.concat([pd.read_parquet(f, columns=["id", "meta"]) for f in sorted((PROC / "pool" / "math").glob("*.parquet"))])
    mm["numina_source"] = mm.meta.map(lambda m: json.loads(m).get("source"))
    m = pv[pv.domain == "math"].merge(mm[["id", "numina_source"]], on="id")
    rows = []
    for src, g in m.groupby("numina_source"):
        g2 = g[g.in_v2]
        a1, a2 = int(g.category.isin(strong).sum()), int(g2.category.isin(strong).sum())
        top = g[g.category.isin(strong)].pb_source.map(PB_SHORT).value_counts()
        rows.append({"NuminaMath source": src, "v1 rows": len(g), "v1 copies": f"{a1:,} ({pct(a1, len(g))})",
                     "v2 rows": len(g2), "v2 copies": f"{a2:,} ({pct(a2, len(g2))})",
                     "matched PerfectBlend source": ", ".join(f"{k} {v:,}" for k, v in top.head(2).items())})
    MS = pd.DataFrame(rows).sort_values("v1 rows", ascending=False).set_index("NuminaMath source")
    MS.to_csv(AUD / "tables" / "math_by_numina_source.csv")
    L += ["### 2b. Math, by NuminaMath source", "",
          "NuminaMath-1.5 itself contains `orca_math` (built from microsoft/orca-math-word-problems-200k) and "
          "`metamath` (from MetaMathQA); PerfectBlend includes both originals.", "", md(MS), ""]

    # ---------------- by sub-domain
    L += ["## 3. By sub-domain (rows that are exact / near-identical)", ""]
    rows = []
    for name, d in pools.items():
        g = d.assign(strong=d.category.isin(strong), vs=d.category == "very_similar").groupby(["domain", "sub_domain"]).agg(
            rows=("id", "size"), copies=("strong", "sum"), very_similar=("vs", "sum"))
        g.columns = pd.MultiIndex.from_product([[name], g.columns])
        rows.append(g)
    S = pd.concat(rows, axis=1).fillna(0).astype(int)
    S.to_csv(AUD / "tables" / "by_sub_domain.csv")
    Ss = pd.DataFrame(index=S.index)
    for name in pools:
        Ss[f"{name}: rows"] = S[(name, "rows")].map("{:,}".format)
        Ss[f"{name}: copies"] = [f"{c:,} ({pct(c, r)})" for c, r in zip(S[(name, "copies")], S[(name, "rows")])]
        Ss[f"{name}: very similar"] = [f"{c:,}" for c in S[(name, "very_similar")]]
    L += [md(Ss), ""]
    sub_top = S[("v1 pool", "copies")].sort_values(ascending=False)
    sub_top = sub_top[sub_top > 0].head(14).index
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(sub_top))[::-1]
    a = S.loc[sub_top, ("v1 pool", "copies")].values
    b = S.loc[sub_top, ("v2 refined pool", "copies")].values
    ax.barh(y + 0.19, a, height=0.36, color="#9ec2ee", label="v1 pool", edgecolor=SURF)
    ax.barh(y - 0.19, b, height=0.36, color="#0d366b", label="v2 refined pool", edgecolor=SURF)
    for yi, va, vb in zip(y, a, b):
        ax.text(va + max(a) * 0.01, yi + 0.19, f"{va:,}", va="center", fontsize=8, color=INK2)
        ax.text(vb + max(a) * 0.01, yi - 0.19, f"{vb:,}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [f"{d}/{s}" for d, s in sub_top], fontsize=9)
    ax.set_xlim(0, max(a) * 1.15)
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlabel("rows that are exact or near-identical copies of a PerfectBlend prompt")
    ax.set_title("Copies of PerfectBlend prompts per sub-domain: v1 pool vs v2 refined pool")
    ax.grid(axis="y", visible=False)
    save(fig, "by_sub_domain.png")

    # ---------------- source collisions
    L += ["## 4. Source collisions (our source × PerfectBlend source)", "",
          "Rows of each of our sources that are exact or near-identical copies, by the PerfectBlend source of the "
          "matched prompt.", ""]
    for name, d in pools.items():
        x = d[d.category.isin(strong)]
        ct = pd.crosstab(x.source_dataset, x.pb_source.map(PB_SHORT))
        ct.to_csv(AUD / "tables" / f"collisions_{name.replace(' ', '_')}.csv")
        L += [f"**{name}**", "", md(ct.assign(total=ct.sum(axis=1)).sort_values("total", ascending=False)), ""]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    pbcols = list(PB_SHORT.values())
    ours = sorted(pv.source_dataset.unique())
    vmax = 1
    cts = {}
    for name, d in pools.items():
        x = d[d.category.isin(strong)]
        ct = pd.crosstab(x.source_dataset, x.pb_source.map(PB_SHORT)).reindex(index=ours, columns=pbcols, fill_value=0)
        cts[name] = ct
        vmax = max(vmax, ct.values.max())
    for ax, (name, ct) in zip(axes, cts.items()):
        im = ax.imshow(np.log10(ct.values + 1), cmap="Blues", vmin=0, vmax=np.log10(vmax + 1), aspect="auto")
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                v = ct.values[i, j]
                if v:
                    ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=7.5,
                            color="white" if np.log10(v + 1) > 0.6 * np.log10(vmax + 1) else INK)
        ax.set_xticks(range(len(pbcols)), pbcols, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(ours)), [o.split("/")[-1] for o in ours] if ax is axes[1] else ours, fontsize=8.5)
        ax.set_title(f"{name}: exact + near-identical rows")
        ax.grid(False)
    fig.suptitle("Which of our sources collide with which PerfectBlend source (cell = our rows; colour = log scale)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "source_collisions.png")

    # ---------------- PB side
    L += ["## 5. PerfectBlend side: how much of each PerfectBlend source is in our data", "",
          "Distinct PerfectBlend prompts that have an exact or near-identical copy among our rows.", ""]
    pbu = pb.drop_duplicates("strict_key")
    rows = {}
    for name, d in pools.items():
        x = d[d.category.isin(strong)]
        hit_idx = np.where(x.exact_pb_idx >= 0, x.exact_pb_idx, x.pb_idx1)
        hit_keys = set(pb.strict_key.values[hit_idx])
        rows[name] = pbu.assign(hit=pbu.strict_key.isin(hit_keys)).groupby("source").hit.sum()
    P = pd.DataFrame(rows)
    P.insert(0, "distinct PB prompts", pbu.source.value_counts())
    P.index = [PB_SHORT.get(i, i) for i in P.index]
    P = P.sort_values("v1 pool", ascending=False)
    P.to_csv(AUD / "tables" / "pb_side.csv")
    Pp = P.copy()
    for name in pools:
        Pp[name] = [f"{int(a):,} ({pct(a, n)})" for a, n in zip(P[name], P["distinct PB prompts"])]
    Pp["distinct PB prompts"] = P["distinct PB prompts"].map("{:,}".format)
    L += [md(Pp), ""]
    pbv["source"] = pb.source.values
    bc = pbv.drop_duplicates().assign(key=pb.strict_key.values).drop_duplicates("key")
    L += ["Nearest pool row for every distinct PerfectBlend prompt (v1 pool), share with cosine ≥ 0.90 / ≥ 0.95:", ""]
    q = bc.groupby("source").best_cos.agg(lambda s: f"{(s >= 0.90).mean():.1%} / {(s >= 0.95).mean():.1%}")
    q.index = [PB_SHORT.get(i, i) for i in q.index]
    L += [md(q.to_frame("cos ≥ 0.90 / ≥ 0.95")), ""]
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(P))[::-1]
    a = 100 * P["v1 pool"] / P["distinct PB prompts"]
    b = 100 * P["v2 refined pool"] / P["distinct PB prompts"]
    ax.barh(y + 0.19, a.values, height=0.36, color="#9ec2ee", label="in v1 pool", edgecolor=SURF)
    ax.barh(y - 0.19, b.values, height=0.36, color="#0d366b", label="in v2 refined pool", edgecolor=SURF)
    for yi, va, vb in zip(y, a.values, b.values):
        ax.text(va + 0.6, yi + 0.19, f"{va:.1f}%", va="center", fontsize=8, color=INK2)
        ax.text(vb + 0.6, yi - 0.19, f"{vb:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, P.index)
    ax.set_xlabel("% of the PerfectBlend source's distinct prompts with an exact / near-identical copy in our data")
    ax.set_title("Share of each PerfectBlend source found in our pools")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "pb_side.png")

    # ---------------- similarity distributions
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    bins = np.linspace(0.3, 1.0, 71)
    for ax, dom in zip(axes.ravel(), DOMS):
        for name, d, col in [("v1 pool", pv, "#9ec2ee"), ("v2 refined pool", pv[pv.in_v2], "#0d366b")]:
            x = d[d.domain == dom].cos1.values
            h, _ = np.histogram(x, bins=bins)
            ax.step(bins[:-1], 100 * h / max(1, len(x)), where="post", color=col, lw=2, label=name)
        for t in (0.85, 0.90, 0.95):
            ax.axvline(t, color=GRID, lw=1, ls="--")
        ax.set_title(NICE[dom], fontsize=11)
        ax.set_ylabel("% of rows")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("cosine to the nearest PerfectBlend prompt")
    fig.suptitle("Similarity of each row to its nearest PerfectBlend prompt (dashed: 0.85 / 0.90 / 0.95)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "similarity_hist.png")

    # ---------------- v1 -> v2 effect
    L += ["## 6. What the v2 refinement did to the overlap", ""]
    rows = []
    for dom in DOMS:
        a_ = pv[pv.domain == dom]
        b_ = a_[a_.in_v2]
        ca, cb = int(a_.category.isin(strong).sum()), int(b_.category.isin(strong).sum())
        rows.append({"domain": dom, "v1 rows": len(a_), "v1 copies": ca, "v1 share": pct(ca, len(a_)),
                     "v2 rows": len(b_), "v2 copies": cb, "v2 share": pct(cb, len(b_)),
                     "copies kept from v1": pct(cb, ca)})
    L += [md(pd.DataFrame(rows).set_index("domain")), "",
          "v2 did not target PerfectBlend: overlap falls in proportion to how much of each domain was cut, plus the "
          "orca_math cap (math) and the copy deletion; it is not removed.", ""]

    # ---------------- examples
    texts = {}
    pool_text = {}
    E = ["# Examples: our row vs nearest PerfectBlend prompt", ""]
    rng = np.random.default_rng(1234)
    pick = []
    for c in ["exact", "exact_loose", "near_identical", "very_similar", "related"]:
        for dom in DOMS:
            x = pv[(pv.category == c) & (pv.domain == dom)]
            if len(x):
                pick.append(x.iloc[rng.choice(len(x), size=min(3, len(x)), replace=False)])
    pick = pd.concat(pick)
    for (dom, sub), g in pick.groupby(["domain", "sub_domain"]):
        t = pd.read_parquet(PROC / "pool" / dom / f"{sub}.parquet", columns=["id", "_dedup_text"])
        pool_text.update(t[t.id.isin(g.id)].set_index("id")._dedup_text.to_dict())
    for r in pick.itertuples():
        j = r.exact_pb_idx if r.exact_pb_idx >= 0 else r.pb_idx1
        E += [f"### {r.category} · {r.domain}/{r.sub_domain} · {r.source_dataset} ↔ {pb.source.iat[j]} · cos {r.cos1:.3f}"
              f" · jaccard {r.jacc1 if r.jacc1 == r.jacc1 else float('nan'):.2f}", "",
              "> **ours:** " + " ".join(str(pool_text.get(r.id, ""))[:500].split()), ">",
              "> **PerfectBlend:** " + " ".join(str(pb.prompt.iat[j])[:500].split()), ""]
    (AUD / "examples.md").write_text("\n".join(E))

    # ---------------- implications
    v2m = m[m.in_v2]
    om = v2m.numina_source.isin(["orca_math", "metamath"])
    rest_copies = int(v2m[~om].category.isin(strong).sum())
    v2p = pv[pv.in_v2 & (pv.domain == "persona_roleplay")]
    L += ["## 7. What it means for the dataset", "",
          f"- **Math is the only real overlap.** {int(v2m.category.isin(strong).sum()):,} of "
          f"{int(pv[pv.in_v2].category.isin(strong).sum()):,} v2 copies are math, and "
          f"{int(v2m[om].category.isin(strong).sum()):,} of those come from NuminaMath's `orca_math` and `metamath` "
          "sources, which are re-distributions of Orca-Math-200k and MetaMathQA (both in PerfectBlend). Virtually every row (99.99 %) of "
          "those two sources has a copy in PerfectBlend.",
          f"- Dropping `orca_math` + `metamath` from v2 removes {int(om.sum()):,} math rows (math {len(v2m):,} → "
          f"{len(v2m) - int(om.sum()):,}) and leaves {rest_copies:,} math copies (mostly `synthetic_math` rewrites of "
          "MetaMathQA problems and AMC/AIME problems also in UltraInteract).",
          f"- **Role-play:** {int(v2p.category.isin(strong).sum()):,} OpenCharacter questions ({pct(int(v2p.category.isin(strong).sum()), len(v2p))}) "
          "are Alpaca / LIMA-style instructions that also appear in UltraFeedback; in our data they are asked to a "
          "character, so the expected answer differs from PerfectBlend's.",
          "- **General chat, coding, science, formal:** essentially disjoint (≤ 0.01 % copies). Coding has 0.4 % "
          "'very similar' rows (TACO / Codewars-style problems that UltraInteract also uses, rewritten by KodCode); "
          "the 'very similar' band is a loose signal for code (embeddings pair unrelated competitive-programming "
          "statements at 0.90–0.94, see `examples.md`).",
          "- **Side finding:** a handful of rows are refusals or non-prompts (e.g. 2 tulu-code rows whose prompt is "
          "\"I'm sorry, I can't assist with that request.\").",
          ""]
    L += ["## 8. Method", "",
          "- PerfectBlend prompt = first human turn of each conversation (87 % are single-turn in a 200K sample); "
          "duplicates inside PerfectBlend (535K repeated prompts, mostly MetaMathQA / UltraInteract with several "
          "answers per question) are counted once on the PerfectBlend side.",
          "- Our side: the content text used throughout the pipeline (question for role-play / SQL, description for "
          "TikZ, statement for Lean, the prompt elsewhere); exact matches are also checked on the full templated prompt.",
          "- **exact**: lower-cased, whitespace-collapsed text equal. **exact_loose**: equal after keeping only letters "
          "and digits. **near_identical**: nearest PerfectBlend prompt by Qwen3-Embedding-0.6B cosine ≥ 0.95 *and* "
          "word-3-gram Jaccard ≥ 0.5 — the same rule the dataset build uses to delete copies. **very_similar**: "
          "cosine ≥ 0.90 (same task or topic, different wording). **related**: 0.85–0.90.",
          "- Embeddings: same model and settings as the dataset build (≤ 512 tokens, no instruction, normalised); "
          "exact top-5 cosine search of every pool row against all distinct PerfectBlend prompts on GPU 0.",
          "- The v2 refined pool is a subset of the v1 pool, so its numbers are the same rows restricted to v2.",
          "", "Examples per category and domain: `examples.md`. Tables (CSV): `tables/`.", ""]
    L.insert(6, "![By domain](figures/by_domain.png)\n")
    txt = "\n".join(L)
    txt = txt.replace("## 3. By sub-domain", "![By sub-domain](figures/by_sub_domain.png)\n\n## 3. By sub-domain", 1)
    txt = txt.replace("## 5. PerfectBlend side", "![Source collisions](figures/source_collisions.png)\n\n## 5. PerfectBlend side", 1)
    txt = txt.replace("## 6. What the v2", "![PerfectBlend side](figures/pb_side.png)\n\n![Similarity](figures/similarity_hist.png)\n\n## 6. What the v2", 1)
    (AUD / "REPORT.md").write_text(txt)
    summ = {name: d.category.value_counts().reindex(CATS).astype(int).to_dict() for name, d in pools.items()}
    write_json(AUD / "summary.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
