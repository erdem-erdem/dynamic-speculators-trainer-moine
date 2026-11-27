"""Markdown tables for reporting/dflash/BACKBONES.md from report.json (export_report.py).

    .venv/bin/python scripts/dflash_port/backbones/report_tables.py [--report PATH] > tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "output/dflash-lora/backbones/report/report.json"
CATS = ["math", "code", "science", "chat", "roleplay", "formal"]


def f(x, nd=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def diff(report, split, a, b):
    d = report["diffs"].get(f"newmix/{split}/{a} − {b}")
    if not d:
        return "–"
    t = d["all"]
    lo, hi = t["ci_tau"]
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{t['d_tau']:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def tables(report):
    arms = report["arms"]
    by = {a["key"]: a for a in arms}
    out = []
    out.append("### Performance (τ; macro over 6 domains; OOD v4 macro over benchmarks)\n")
    out.append("| Arm | validation τ | test τ | test AR | test full-block | OOD τ | train h | params (M) |")
    out.append("|---|---|---|---|---|---|---|---|")
    for a in arms:
        p = a["performance"]
        t = p.get("test", {}).get("all", {})
        params = (a.get("dynamism") or {}).get("parameter_counts", {}).get("total")
        secs = (a.get("cost") or {}).get("train_seconds")
        out.append(
            f"| {a['display']} | {f(p.get('validation', {}).get('all', {}).get('tau'))} | {f(t.get('tau'))} | "
            f"{f(t.get('rate'))} | {f(t.get('full_acc'))} | {f(p.get('ood', {}).get('all', {}).get('tau'))} | "
            f"{f(secs / 3600, 2) if secs else '–'} | {f(params / 1e6, 1) if params else '–'} |"
        )
    out.append("\n### Paired differences, test τ (95 % CI, paired bootstrap stratified by domain; * = CI excludes 0)\n")
    refs = [("24K static r64", "static"), ("24K generator r64", "big generator"), ("24K AMB r64", "A·M·B")]
    out.append("| Arm | " + " | ".join(f"− {n}" for _, n in refs) + " |")
    out.append("|---|" + "---|" * len(refs))
    for a in arms:
        if a["family"] == "reference":
            continue
        out.append(f"| {a['display']} | " + " | ".join(diff(report, "test", a["label"], r) for r, _ in refs) + " |")
    pairs = [("A1", "M"), ("A2", "A1"), ("A3", "A2"), ("A3", "M"), ("D3", "A1"), ("C1", "A1"), ("C2", "C1"),
             ("C3", "M"), ("CT05", "CT1")]
    out.append("\n### Planned comparisons (PLAN §5), test τ\n")
    out.append("| Comparison | Δτ test | Δτ OOD |")
    out.append("|---|---|---|")
    for a, b in pairs:
        if a in by and b in by:
            out.append(f"| {by[a]['display']} − {by[b]['display']} | {diff(report, 'test', by[a]['label'], by[b]['label'])} | "
                       f"{diff(report, 'ood', by[a]['label'], by[b]['label'])} |")
    out.append("\n### Test τ per domain\n")
    out.append("| Arm | " + " | ".join(CATS) + " |")
    out.append("|---|" + "---|" * len(CATS))
    for a in arms:
        c = a["performance"].get("test", {}).get("categories", {})
        out.append(f"| {a['display']} | " + " | ".join(f(c.get(x, {}).get("tau"), 2) for x in CATS) + " |")
    out.append("\n### Reading controls (600 validation rows; Δτ vs own, 95 % CI) and reading gate (PLAN §7.2)\n")
    keys = ["base", "bias_only", "swap_same", "swap_cross", "mean", "centroid", "pca_2"]
    out.append("| Arm | own τ | " + " | ".join(keys) + " | gate |")
    out.append("|---|---|" + "---|" * len(keys) + "---|")
    for a in arms:
        c = (a.get("controls") or {}).get("summary")
        if not c:
            continue
        cells = []
        for k in keys:
            v = c.get(k, {}).get("vs_reference")
            cells.append("–" if not v else f"{v['delta']:+.3f}" + ("*" if v["hi"] < 0 or v["lo"] > 0 else ""))
        g = a.get("reading_gate") or {}
        gate = "pass" if g.get("pass") else ("fail (" + ", ".join(k.replace("own_beats_", "") for k, v in g.items()
                                                                   if k != "pass" and v is not True) + ")") if g else "–"
        out.append(f"| {a['display']} | {f(c['own']['tau'])} | " + " | ".join(cells) + f" | {gate} |")
    out.append("\n### Dynamism of the generated ΔW (600 validation rows, pooled over the 20 modules)\n")
    out.append("| Arm | ρ | dynamic share | η² (domain) | effective rank | k90 | top-2 PCs | ρ q / k / v / o |")
    out.append("|---|---|---|---|---|---|---|---|")
    for a in arms:
        d = a.get("dynamism")
        if not d:
            continue
        p, t = d["pooled"], d.get("types", {})
        types = " / ".join(f(t.get(x, {}).get("rho"), 2) for x in ("q_proj", "k_proj", "v_proj", "o_proj"))
        ex = p.get("explained", [])
        out.append(f"| {a['display']} | {f(p['rho'])} | {f(p['dynamic_share'], 4)} | {f(p['eta2'])} | {f(p['erank'], 2)} | "
                   f"{p['k90']} | {f(ex[1] if len(ex) > 1 else None)} | {types} |")
    out.append("\n### Module knockouts (600 validation rows; Δτ vs own)\n")
    out.append("| Arm | mean:all | mean q / k / v / o | static q / k / v / o |")
    out.append("|---|---|---|---|")
    for a in arms:
        k = (a.get("knockouts") or {}).get("summary")
        if not k:
            continue
        g = lambda n: f(k.get(n, {}).get("vs_own", {}).get("delta"), 3, True)  # noqa: E731
        out.append(f"| {a['display']} | {g('mean:all')} | " +
                   " / ".join(g(f"mean:{t}") for t in ("q_proj", "k_proj", "v_proj", "o_proj")) + " | " +
                   " / ".join(g(f"static:{t}") for t in ("q_proj", "k_proj", "v_proj", "o_proj")) + " |")
    out.append("\n### Cost\n")
    out.append("| Arm | GPU s/update (median) | generator ms/prompt | peak GPU GiB | clipped share |")
    out.append("|---|---|---|---|---|")
    for a in arms:
        w = (a.get("wandb") or {}).get("summary") or {}
        if not w:
            continue
        out.append(f"| {a['display']} | {f(w.get('gpu_compute_seconds_median'), 2)} | {f(w.get('gen_ms_median'), 1)} | "
                   f"{f(w.get('peak_gib'), 1)} | {f(w.get('clipped_mean'), 3)} |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    print(tables(json.loads(args.report.read_text())))


if __name__ == "__main__":
    main()
