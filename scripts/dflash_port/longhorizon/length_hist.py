"""Response-length histograms (2026-12-02): existing no-think responses (n0002-full, 1.2M; OOD v4) vs the thinking pilot.

Writes `output/dflash-lora/longhorizon/lengths/{hist.json, lengths_overview.png, lengths_by_domain.png}`.
Log2 bins (4 per octave, 2 .. 40,960 tokens) so 4K-capped no-think and 32K-capped thinking answers share one axis.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
L = ROOT / "output/dflash-lora/longhorizon/lengths"
PILOT = ROOT / "output/dflash-lora/longhorizon/pilot/lengths.parquet"
CATS = ["math", "code", "science", "chat", "roleplay", "formal"]
EDGES = 2.0 ** np.arange(1, 15.4, 0.25)  # 2 .. ~43K
NOTHINK, THINK = "#257de0", "#f47230"


def q(s):
    s = pd.Series(s)
    return {"n": int(len(s)), "mean": round(float(s.mean()), 1), **{f"p{p}": float(s.quantile(p / 100)) for p in (10, 50, 90, 99)},
            "max": int(s.max())}


def main():
    nt = pd.read_parquet(L / "n0002_full_lengths.parquet")
    nt = nt[nt.response > 0]
    th = pd.read_parquet(PILOT) if PILOT.exists() else None
    out = {"edges": EDGES.round(1).tolist(), "nothink": {}, "think": {}, "think_reasoning": {}, "think_answer": {}}
    for c in ["all", *CATS]:
        s = nt if c == "all" else nt[nt.category == c]
        out["nothink"][c] = {"hist": np.histogram(s.response, EDGES)[0].tolist(), "stats": q(s.response),
                             "cap_rate": round(float((s.finish_reason == "length").mean()), 4)}
        if th is not None:
            t = th if c == "all" else th[th.category == c]
            out["think"][c] = {"hist": np.histogram(t.tokens, EDGES)[0].tolist(), "stats": q(t.tokens),
                               "cap_rate": round(float(t.cap.mean()), 4), "loop_rate": round(float(t.loop.mean()), 4)}
            out["think_reasoning"][c] = q(t.think_tokens)
            out["think_answer"][c] = q(t.answer_tokens)
    (L / "hist.json").write_text(json.dumps(out, indent=1))

    def panel(ax, c, title):
        s = nt if c == "all" else nt[nt.category == c]
        w = np.histogram(s.response, EDGES)[0] / len(s)
        ax.stairs(w, EDGES, fill=True, color=NOTHINK, alpha=0.35)
        ax.stairs(w, EDGES, color=NOTHINK, lw=2, label=f"no-think, 4K cap (n={len(s):,}; median {s.response.median():.0f})")
        if th is not None:
            t = th if c == "all" else th[th.category == c]
            w = np.histogram(t.tokens, EDGES)[0] / len(t)
            ax.stairs(w, EDGES, fill=True, color=THINK, alpha=0.30)
            ax.stairs(w, EDGES, color=THINK, lw=2, label=f"thinking, 32K cap (n={len(t):,}; median {t.tokens.median():.0f})")
        for x in (4096, 32768):
            ax.axvline(x, color="#999", lw=1, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xlim(8, 45000)
        ax.set_xticks([16, 64, 256, 1024, 4096, 16384, 32768], ["16", "64", "256", "1K", "4K", "16K", "32K"])
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    panel(ax, "all", "Response length, all domains (share of rows per bin; log2 x, 4 bins per octave)")
    ax.set_xlabel("response tokens")
    fig.tight_layout()
    fig.savefig(L / "lengths_overview.png", dpi=150)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, c in zip(axs.flat, CATS):
        panel(ax, c, c)
    for ax in axs[1]:
        ax.set_xlabel("response tokens")
    fig.tight_layout()
    fig.savefig(L / "lengths_by_domain.png", dpi=150)
    print(json.dumps({k: {c: v[c]["stats"] if "stats" in v.get(c, {}) else v.get(c) for c in ["all", *CATS] if c in v}
                      for k, v in out.items() if k != "edges"}, indent=0)[:4000])


if __name__ == "__main__":
    main()
