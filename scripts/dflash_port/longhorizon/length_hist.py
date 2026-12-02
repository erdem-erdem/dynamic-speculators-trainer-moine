"""Response-length histograms (2026-12-02): no-think stored answers vs thinking pilots, for NEWMIX and Nemotron.

Writes `output/dflash-lora/longhorizon/lengths/{hist.json, lengths_<dataset>_<scale>.png}`.
- NEWMIX: no-think n0002-full (1.2M), thinking pilot `pilot/` (2,400; 400 per domain).
- Nemotron: no-think r0002-100k (100K, the first trainings), thinking pilot `pilot_nemotron/` (2,400; 600 per category).
Two binnings so both views exist: log2 (4 bins per octave, 2 .. ~43K) and linear (256-token bins, 0 .. 33,024).
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LH = ROOT / "output/dflash-lora/longhorizon"
L = LH / "lengths"
DATASETS = {
    "newmix": {"label": "NEWMIX (6-domain, 1.2M)", "cats": ["math", "code", "science", "chat", "roleplay", "formal"],
               "nothink": L / "n0002_full_lengths.parquet", "think": LH / "pilot/lengths.parquet"},
    "nemotron": {"label": "Nemotron v2 (4 categories, first trainings)", "cats": ["math", "code", "stem", "chat"],
                 "nothink": L / "nemotron_r0002_lengths.parquet", "think": LH / "pilot_nemotron/lengths.parquet"},
}
EDGES = {"log2": 2.0 ** np.arange(1, 15.4, 0.25), "linear": np.arange(0, 33024 + 1, 256, dtype=float)}
NOTHINK, THINK = "#257de0", "#f47230"


def q(s):
    s = pd.Series(s)
    return {"n": int(len(s)), "mean": round(float(s.mean()), 1),
            **{f"p{p}": float(s.quantile(p / 100)) for p in (10, 50, 90, 99)}, "max": int(s.max())}


def load(ds):
    nt = pd.read_parquet(ds["nothink"])
    nt = nt[nt.response > 0].rename(columns={"response": "tokens"})
    nt["cap"] = nt.finish_reason == "length"
    th = pd.read_parquet(ds["think"]) if ds["think"].exists() else None
    return nt, th


def main():
    out = {"edges": {k: v.round(1).tolist() for k, v in EDGES.items()}, "datasets": {}}
    for name, ds in DATASETS.items():
        nt, th = load(ds)
        d = out["datasets"][name] = {"label": ds["label"], "cats": ds["cats"], "nothink": {}, "think": {}}
        for c in ["all", *ds["cats"]]:
            s = nt if c == "all" else nt[nt.category == c]
            d["nothink"][c] = {"h": {k: np.histogram(s.tokens, e)[0].tolist() for k, e in EDGES.items()},
                               "s": q(s.tokens), "cap": round(float(s.cap.mean()), 4)}
            if th is not None:
                t = th if c == "all" else th[th.category == c]
                d["think"][c] = {"h": {k: np.histogram(t.tokens, e)[0].tolist() for k, e in EDGES.items()},
                                 "s": q(t.tokens), "cap": round(float(t.cap.mean()), 4), "loop": round(float(t.loop.mean()), 4),
                                 "reason": q(t.think_tokens), "answer": q(t.answer_tokens),
                                 "over": {str(x): round(float((t.tokens > x).mean()), 4) for x in (4096, 8192, 16384)}}
        for scale in EDGES:
            plot(name, ds, nt, th, scale)
    (L / "hist.json").write_text(json.dumps(out, separators=(",", ":")))


def plot(name, ds, nt, th, scale):
    E = EDGES[scale]
    cats = ["all", *ds["cats"]]
    cols = 4 if len(cats) > 5 else len(cats)
    rows = int(np.ceil(len(cats) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.3 * rows), squeeze=False)
    for ax in axs.flat[len(cats):]:
        ax.axis("off")
    for ax, c in zip(axs.flat, cats):
        for df, col, lab in ((nt, NOTHINK, "no-think 4K cap"), (th, THINK, "thinking 32K cap")):
            if df is None:
                continue
            s = df if c == "all" else df[df.category == c]
            w = np.histogram(s.tokens, E)[0] / len(s)
            ax.stairs(w, E, fill=True, color=col, alpha=0.28)
            ax.stairs(w, E, color=col, lw=1.6, label=f"{lab} (n={len(s):,}, median {s.tokens.median():.0f})")
        for x in (4096, 32768):
            ax.axvline(x, color="#999", lw=1, ls="--")
        if scale == "log2":
            ax.set_xscale("log", base=2)
            ax.set_xlim(8, 45000)
            ax.set_xticks([16, 64, 256, 1024, 4096, 16384, 32768], ["16", "64", "256", "1K", "4K", "16K", "32K"])
        else:
            ax.set_xlim(0, 33024)
            ax.set_xticks([0, 4096, 8192, 16384, 24576, 32768], ["0", "4K", "8K", "16K", "24K", "32K"])
        ax.set_title(c, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(f"{ds['label']}: response length, share of rows per bin ({scale} x)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(L / f"lengths_{name}_{scale}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
