"""BACKBONES report data: one JSON with every number the report and the artifact use (PLAN §7).

    .venv/bin/python scripts/dflash_port/newmix/analysis.py --resamples 5000     # performance + paired bootstrap
    scripts/dflash_port/backbones/analysis_queue.sh ...                          # controls, dynamism, knockouts, probes
    .venv/bin/python scripts/dflash_port/backbones/export_report.py [--no-wandb]  # -> output/dflash-lora/backbones/report/report.json

Arms: the 10 BACKBONES runs plus the NEWMIX 24K reference arms (base, static r64, big generator r64, A·M·B r64, full
FT), all trained/evaluated on the same NEWMIX 24K data, schedule (4,000 updates = 3 epochs, 18 prompts/update), KL
recipe, evaluation rows (600 validation, 1,200 test, OOD v4) and seed. Missing pieces are listed in `missing`.
τ = accepted length per 16-token block incl. the bonus token; rate = (τ − 1) / 15; "all" = macro over the 6 domains.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "output/dflash-lora/newmix/analysis/analysis.json"
OUT_DIR = ROOT / "output/dflash-lora/backbones"
RUNS = Path("/workspace/yusuf/runs/dflash/newmix24k")
WANDB_PATH = "yusuf-erd-erdem-y-ld-z-technical-university/dyn-spec-dflash-v1"

# key, analysis label, run name, display, family, analysis key (analysis_queue output suffix), recipe
ARMS = [
    ("base", "base", None, "Base drafter (no LoRA)", "reference", None),
    ("static", "24K static r64", "newmix24k-static-lora-attn-r64-3ep-kl", "Static LoRA r64", "reference", None),
    ("big", "24K generator r64", "newmix24k-generator-attn-r64-3ep-kl-pt256", "Big MLP generator r64 (448.8M)",
     "reference", "generator_pt256_kl_r64_24k"),
    ("amb", "24K AMB r64", "newmix24k-amb-attn-r64-3ep-kl-pt256", "A·M·B core generator r64 (MLP)", "reference",
     "amb_r64_24k"),
    ("fullft", "24K full FT", "newmix24k-full-ft-3ep-kl", "Full drafter fine-tune", "reference", None),
    ("M", "24K bb M", "newmix24k-bb-mlp-r64-3ep-kl", "M: token MLP", "backbone", "mlp"),
    ("A1", "24K bb A1", "newmix24k-bb-attn-self-r64-3ep-kl", "A1: self-attention", "backbone", "attn_self"),
    ("A2", "24K bb A2", "newmix24k-bb-attn-cross-r64-3ep-kl", "A2: self + cross-attention", "backbone", "attn_cross"),
    ("A3", "24K bb A3", "newmix24k-bb-attn-crossonly-r64-3ep-kl", "A3: cross-attention only", "backbone",
     "attn_crossonly"),
    ("D3", "24K bb D3", "newmix24k-bb-denoise-k4-r64-3ep-kl", "D3: denoising (K = 4)", "backbone", "denoise"),
    ("C1", "24K bb C1", "newmix24k-bb-conv1d-r64-3ep-kl", "C1: 1D convolution", "backbone", "conv1d"),
    ("C2", "24K bb C2", "newmix24k-bb-conv2d-r64-3ep-kl", "C2: 2D convolution", "backbone", "conv2d"),
    ("C3", "24K bb C3", "newmix24k-bb-hyperconv-r64-3ep-kl", "C3: hyper-convolution", "backbone", "hyperconv"),
    ("CT1", "24K contr 0.1", "newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p1", "Big generator + contrastive λ 0.1",
     "contrastive", "contr0p1"),
    ("CT05", "24K contr 0.05", "newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p05",
     "Big generator + contrastive λ 0.05", "contrastive", "contr0p05"),
]
SPLITS = ("validation", "test", "ood")
CONTROL_KEYS = ("own", "base", "swap_same", "swap_cross", "bias_only", "own_dense", "mean", "centroid",
                "coef_-1", "coef_0.5", "coef_1.5", "coef_2", "pca_1", "pca_2", "pca_4", "pca_8", "pca_16",
                "zbar", "dbar")


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def strip_records(value):
    """Drop per-row records (large) from an analysis output."""
    return {k: v for k, v in value.items() if k not in ("records", "rows", "seconds_per_row")}


def performance(analysis, label):
    out = {}
    for split in SPLITS:
        s = analysis["newmix"].get(label, {}).get(split)
        if s:
            out[split] = {"all": s["all"], "categories": {c: {k: v for k, v in x.items() if k in ("tau", "full_acc", "rate")}
                                                          for c, x in s["categories"].items()}}
    return out


def reading_gate(controls, diffs, label):
    """PLAN §7.2: own > swap_same (significant), own > centroid (significant), own > static r64 (test, significant)."""
    if controls is None:
        return None
    s = controls["summary"]

    def beats(name):  # control minus reference: CI entirely below 0 = own significantly better
        v = s.get(name, {}).get("vs_reference")
        return None if v is None else v["hi"] < 0

    static = (diffs.get(f"newmix/test/{label} − 24K static r64")
              or diffs.get(f"newmix/test/{label.removesuffix(' r64')} − static"))  # reference-arm key style
    vs_static = None if static is None else static["all"]["ci_tau"][0] > 0
    gate = {"own_beats_swap_same": beats("swap_same"), "own_beats_centroid": beats("centroid"),
            "own_beats_static_test": vs_static}
    gate["pass"] = all(v is True for v in gate.values())
    return gate


def run_cost(run):
    if run is None:
        return {}
    rec = load(RUNS / run / "run_record_train.json")
    if not rec:
        return {}
    return {"train_seconds": (rec.get("finished") or 0) - (rec.get("started") or 0) if rec.get("finished") else None,
            "status": rec.get("status"), "git_sha": rec.get("git_sha") or rec.get("git", {}).get("sha")}


def wandb_series(names):
    """Per-run training series and summaries from W&B (loss, grad norm, s/update, peak memory, contrastive)."""
    import wandb  # noqa: PLC0415

    api = wandb.Api(timeout=60)
    # W&B "sections" layout names (tracking_layout.sectioned_metrics) -> short keys used in the report.
    names_map = {
        "loss": "training_losses/drafter_loss",
        "grad_norm": "optimization/grad_norm",
        "clipped": "optimization/gradient_clipped",
        "gpu_compute_seconds": "training_performance/gpu_compute_seconds",
        "peak_gib": "resources/gpu_peak_allocated_gib",
        "gen_ms": "training_performance/generator_forward_ms_per_cohort",
        **{f"contrastive_{k}": f"training_performance/contrastive_{k}"
           for k in ("loss", "gap", "gap_same", "gap_cross", "active_frac", "same_share")},
    }
    keys = list(names_map)
    out = {}
    for name in names:
        try:
            runs = [r for r in api.runs(WANDB_PATH, filters={"display_name": {"$regex": f"^dflash-{name}-gseed"}})]
        except Exception as error:  # noqa: BLE001
            out[name] = {"error": repr(error)}
            continue
        if not runs:
            continue
        run = max(runs, key=lambda r: r.created_at)
        rows = []
        for row in run.scan_history(page_size=1000):
            step = row.get("optimizer_step")
            if step is None:
                continue
            flat = {k: row[v] for k, v in names_map.items() if row.get(v) is not None}
            if flat:
                rows.append({"step": step, **flat})
        series = {}
        for k in keys:
            pts = [(r["step"], r[k]) for r in rows if k in r]
            if pts:  # thin to <= 400 points (mean per bucket)
                bucket = max(1, len(pts) // 400)
                series[k] = [[pts[i][0], sum(v for _, v in pts[i:i + bucket]) / len(pts[i:i + bucket])]
                             for i in range(0, len(pts), bucket)]
        summ = {}
        for k in ("gpu_compute_seconds", "gen_ms", "clipped"):
            vals = [r[k] for r in rows if k in r]
            if vals:
                summ[k + ("_mean" if k == "clipped" else "_median")] = (
                    sum(vals) / len(vals) if k == "clipped" else sorted(vals)[len(vals) // 2])
        peaks = [r["peak_gib"] for r in rows if "peak_gib" in r]
        if peaks:
            summ["peak_gib"] = max(peaks)
        out[name] = {"url": run.url, "series": series, "summary": summ}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, default=ANALYSIS)
    p.add_argument("--out", type=Path, default=OUT_DIR / "report/report.json")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args(argv)
    analysis = load(args.analysis) or {"newmix": {}, "diffs": {}, "curves": {}}
    diffs = analysis.get("diffs", {})
    report = {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "missing": [], "arms": [],
              "diffs": {}, "smoke": load(OUT_DIR / "report/smoke.json")}
    labels = {a[1] for a in ARMS}
    for name, value in diffs.items():  # keep only pairs among our arms (24K)
        parts = name.split("/", 2)
        if len(parts) == 3 and parts[0] == "newmix" and any(l in parts[2] for l in labels):
            report["diffs"][name] = value
    for key, label, run, display, family, akey in ARMS:
        arm = {"key": key, "label": label, "run": run, "display": display, "family": family,
               "performance": performance(analysis, label), "curve": analysis.get("curves", {}).get(label),
               "cost": run_cost(run)}
        if not arm["performance"]:
            report["missing"].append(f"{key}: performance")
        if akey:
            c = load(OUT_DIR / f"controls/controls_{akey}.json")
            arm["controls"] = None if c is None else {
                "summary": {k: v for k, v in c["summary"].items() if k in CONTROL_KEYS},
                "own_win_share": c.get("own_win_share"), "pca": c.get("pca")}
            arm["reading_gate"] = reading_gate(c, diffs, label)
            for kind in ("dynamism", "knockouts"):
                v = load(OUT_DIR / f"{kind}/{kind}_{akey}.json")
                arm[kind] = None if v is None else strip_records(v)
                if v is None:
                    report["missing"].append(f"{key}: {kind}")
            if c is None:
                report["missing"].append(f"{key}: controls")
            probes = {}
            for f in sorted((OUT_DIR / "probes").glob(f"*_{akey}.json")):
                probe = f.name[: -len(f"_{akey}.json")]
                if probe in ("attention", "denoise", "film", "hyperconv", "mlp"):
                    v = load(f)
                    if probe == "denoise":
                        v.pop("seed_spread_rel_per_row", None)
                    probes[probe] = v
            arm["probes"] = probes
        report["arms"].append(arm)
    if not args.no_wandb:
        series = wandb_series([a[2] for a in ARMS if a[2]])
        for arm in report["arms"]:
            arm["wandb"] = series.get(arm["run"]) if arm["run"] else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, default=float))
    print(f"[export] {len(report['arms'])} arms, {len(report['diffs'])} diffs -> {args.out}; missing: {report['missing']}")


if __name__ == "__main__":
    main()
