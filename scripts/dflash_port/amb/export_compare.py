"""Five-way comparison data (user mandate 2026-11-21): base drafter vs static LoRA r64 vs generator r64 ("big") vs
AMB core generator r64 ("M generator", ΔW = B·M(x)·A) vs full drafter fine-tune, on NEWMIX 24K and 102K.

    .venv/bin/python scripts/dflash_port/newmix/analysis.py --resamples 5000      # paired bootstrap, every arm
    .venv/bin/python scripts/dflash_port/amb/export_compare.py [--analysis PATH]  # -> compare.json + page

Reads output/dflash-lora/newmix/analysis/analysis.json (or --analysis), the reading-control summaries
(output/dflash-lora/newmix/controls/, output/dflash-lora/amb/controls/) and the run folders for training time.
Writes output/dflash-lora/amb/compare/compare.json and, if the page template exists, injects that JSON into
scripts/dflash_port/amb/page/index.html (between the DATA markers). Metrics as compare_arms.py: τ = accepted length
per 16-token block incl. the bonus token; acceptance rate = (τ − 1) / 15; "all" = macro over the 6 domains (OOD: over
benchmarks); Δ with 95 % CI from a paired bootstrap stratified by domain. Missing runs are listed in `missing`.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "output/dflash-lora/newmix/analysis/analysis.json"
OUT = ROOT / "output/dflash-lora/amb/compare/compare.json"
PAGE = ROOT / "scripts/dflash_port/amb/page/index.html"
RUNS = Path("/workspace/yusuf/runs/dflash")
SIZES = {"24K": ("newmix24k", 24_000, 4_000), "102K": ("newmix100k", 102_000, 17_000)}
ARMS = [  # key, analysis label suffix, run name suffix, display name
    ("base", None, None, "Base drafter"),
    ("static", "static r64", "static-lora-attn-r64-3ep-kl", "Static LoRA r64"),
    ("generator", "generator r64", "generator-attn-r64-3ep-kl-pt256", "Generator r64 (big)"),
    ("amb", "AMB r64", "amb-attn-r64-3ep-kl-pt256", "M generator (A·M·B) r64"),
    ("fullft", "full FT", "full-ft-3ep-kl", "Full fine-tune"),
]
DIFF_NAME = {"static": "static", "generator": "generator", "amb": "AMB", "fullft": "full FT"}
SPLITS = {"validation": "validation", "test": "test", "ood": "OOD v4"}
CONTROLS = {"generator": ROOT / "output/dflash-lora/newmix/controls/controls_{n}.json",
            "amb": ROOT / "output/dflash-lora/amb/controls/controls_{n}.json"}
CONTROL_FILE_SIZE = {"24K": "24k", "102K": "100k"}


def r(x, n=4):
    return None if x is None else round(float(x), n)


def ci(d, key="ci_tau"):
    return None if d is None else [r(d[key][0]), r(d[key][1])]


def run_info(size, arm):
    tier, _, _ = SIZES[size]
    name = next(a[2] for a in ARMS if a[0] == arm)
    run = RUNS / tier / f"{tier}-{name}"
    out = {"run": run.name}
    for res in sorted(run.glob("pretraining/*/result.json"))[-1:]:
        j = json.loads(res.read_text())
        out |= {"training_seconds": r(j.get("training_seconds"), 0), "parameters": j.get("trainable_parameters"),
                "updates": j.get("completed_updates")}
    for w in sorted(run.glob("pretraining/*/wandb.json"))[-1:]:
        try:
            out["wandb"] = json.loads(w.read_text()).get("url")
        except (ValueError, AttributeError):
            pass
    hub = run / "hub.json"
    if hub.exists():
        j = json.loads(hub.read_text())
        out |= {"hub": j.get("repo"), "hub_bytes": j.get("bytes"), "hub_private": j.get("private")}
    else:
        out["hub"] = None  # not (yet) on the Hub: the run folder is the saved copy
    return out


def control_summary(path):
    if not path.exists():
        return None
    c = json.loads(path.read_text())
    s = c["summary"]
    keep = {}
    for k, v in s.items():
        vs = v.get("vs_reference") or {}
        keep[k] = {"tau": r(v["tau"]), "delta": r(vs.get("delta")), "lo": r(vs.get("lo")), "hi": r(vs.get("hi"))}
    return {"variants": keep, "own_win_share": {k: r(v, 3) for k, v in c.get("own_win_share", {}).items()},
            "rows": len(c.get("rows", []))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=ANALYSIS)
    args = ap.parse_args()
    a = json.loads(args.analysis.read_text())
    diffs, nm = a["diffs"], a["newmix"]
    out = {"source": str(args.analysis.relative_to(ROOT) if args.analysis.is_relative_to(ROOT) else args.analysis.name),
           "missing": [m for m in a["missing"] if not m.startswith(("xeval", "nemotron"))],
           "arms": [{"key": k, "name": d} for k, _, _, d in ARMS], "domains": [], "sizes": {}}
    for size in SIZES:
        S = {"arms": {}, "pairs": {}, "controls": {}, "curves": {}}
        for key, suffix, _, _ in ARMS:
            label = "base" if key == "base" else f"{size} {suffix}"
            A = {"splits": {}}
            if key != "base":
                A["info"] = run_info(size, key)
                cur = a["curves"].get(label)
                if cur:
                    S["curves"][key] = [{"update": p["update"], "tau": r(p["tau"])} for p in cur["points"]]
            for split in SPLITS:
                s = nm.get(label, {}).get(split)
                if s is None:
                    continue
                d = diffs.get(f"newmix/{split}/{label} − base") if key != "base" else None
                dom = {}
                for cat, c in s["categories"].items():
                    dc = d and d.get(cat)
                    dom[cat] = {"tau": r(c["tau"]), "rate": r(c["rate"]), "d_tau": r(dc and dc["d_tau"]),
                                "ci": ci(dc), "rows": c["rows"]}
                A["splits"][split] = {"tau": r(s["all"]["tau"]), "rate": r(s["all"]["rate"]),
                                      "full_acc": r(s["all"]["full_acc"]), "rows": s["rows"],
                                      "d_tau": r(d and d["all"]["d_tau"]), "ci": ci(d and d["all"]),
                                      "rel_tau_pct": r(d and d["all"]["rel_tau_pct"], 2),
                                      "rel_rate_pct": r(d and d["all"]["rel_rate_pct"], 2), "domains": dom}
            S["arms"][key] = A
        trained = [k for k, *_ in ARMS if k != "base"]
        for i, x in enumerate(trained):
            for y in trained[i + 1:]:
                for split in SPLITS:
                    for a_, b_ in ((y, x), (x, y)):
                        d = diffs.get(f"newmix/{split}/{size} {DIFF_NAME[a_]} − {DIFF_NAME[b_]}")
                        if d:
                            S["pairs"].setdefault(f"{a_}-{b_}", {})[split] = {
                                "d_tau": r(d["all"]["d_tau"]), "ci": ci(d["all"]),
                                "domains": {c: {"d_tau": r(v["d_tau"]), "ci": ci(v)} for c, v in d.items() if c != "all"}}
                            break
        for key, pattern in CONTROLS.items():
            cs = control_summary(Path(str(pattern).format(n=CONTROL_FILE_SIZE[size])))
            if cs:
                S["controls"][key] = cs
        out["sizes"][size] = S
    base = nm.get("base", {}).get("test", {}).get("categories", {})
    out["domains"] = [c for c in ["math", "code", "science", "chat", "roleplay", "formal"] if c in base]
    out["ood_benchmarks"] = sorted(nm.get("base", {}).get("ood", {}).get("categories", {}))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, separators=(",", ":"))
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text) / 1024:.0f} KiB); missing: {out['missing']}")
    if PAGE.exists():
        html = PAGE.read_text()
        new, n = re.subn(r"(<script id=\"compare-data\" type=\"application/json\">)(.*?)(</script>)",
                         lambda m: m.group(1) + text.replace("</", "<\\/") + m.group(3), html, flags=re.S)
        if n == 1:
            PAGE.write_text(new)
            print(f"injected into {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
