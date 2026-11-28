"""Compact data for the BACKBONES results page (reporting/dflash/pages/backbones/).

    .venv/bin/python scripts/dflash_port/backbones/build_page.py

Reads output/dflash-lora/backbones/report/report.json (export_report.py), the analysis outputs and the smoke archives,
and writes reporting/dflash/pages/backbones/data.json (committed, so the page can be rebuilt without the run outputs).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "output/dflash-lora/backbones/report/report.json"
OUT = ROOT / "reporting/dflash/pages/backbones/data.json"
PROBES = ROOT / "output/dflash-lora/backbones/probes"
SMOKE = Path("/workspace/yusuf/runs/backbones/smoke")
SHORT = {"base": "Base", "static": "Static r64", "big": "Big generator", "amb": "A·M·B", "fullft": "Full FT",
         "M": "M", "A1": "A1", "A2": "A2", "A3": "A3", "D3": "D3", "C1": "C1", "C2": "C2", "C3": "C3",
         "CT1": "Contrastive λ 0.1", "CT05": "Contrastive λ 0.05"}
SUB = {"M": "mlp", "A1": "attention", "A2": "attention", "A3": "attention", "D3": "diffusion", "C1": "conv",
       "C2": "conv", "C3": "conv"}
CONTROLS = ("base", "bias_only", "swap_same", "swap_cross", "mean", "centroid", "pca_2", "pca_8")
TYPES = ("q_proj", "k_proj", "v_proj", "o_proj")


def r(x, n=4):
    return None if x is None else round(float(x), n)


def thin(points, n=160):
    step = max(1, len(points) // n)
    return [[p[0], r(p[1], 5)] for p in points[::step]]


POSTHOC = ROOT / "output/dflash-lora/backbones/posthoc"
AKEY = {"big": "generator_pt256_kl_r64_24k", "amb": "amb_r64_24k", "M": "mlp", "A1": "attn_self", "A2": "attn_cross",
        "A3": "attn_crossonly", "D3": "denoise", "C1": "conv1d", "C2": "conv2d", "C3": "hyperconv",
        "CT1": "contr0p1", "CT05": "contr0p05"}
# Values the generator writes per request (prompt-dependent outputs): A and B in full (8,519,680 at r64 over the 20
# modules) for the legacy factor heads and the token arms (1,280 tokens x (in + out)); 20 x 64 x 64 for A·M·B.
GENERATED = {"amb": 81_920}


def posthoc(key):
    path = POSTHOC / f"posthoc_{AKEY.get(key, '')}.json"
    if key not in AKEY or not path.exists():
        return None
    d = json.loads(path.read_text())
    cap, info, la, mv = d["rho_capacity"], d["prompt_info"], d["loss_attribution"], d["movement"]
    return {
        "rho": {t: r(v["rho"], 5) for t, v in cap["per_type"].items()},
        "pr_type": {t: r(v["pr"], 3) for t, v in cap["per_type"].items()},
        "pr": r(cap["pr_pooled"], 3), "available": cap["available"], "limit": cap["design_limit"],
        "util": r(cap["utilisation_pooled"], 4), "generated": GENERATED.get(key, 8_519_680),
        "gaps": {k: r(info[f"gap_{k}"], 5) for k in ("same", "cross", "null")}, "loss_own": r(info["loss_own"], 5),
        "cond": {k: r(v, 4) for k, v in info["condition"].items()},
        **{f"{tag}": {"attr": {k: r(v, 6) for k, v in la[key]["attribution"].items()}, "change": r(la[key]["change"], 6),
                      "init": r(la[key]["init"], 5), "final": r(la[key]["final"], 5),
                      "alone": {k: r(v, 6) for k, v in la[key]["alone"].items()}, "rows": la[key]["rows"]}
           for tag, key in (("split_tau", "tau_validation"), ("split_obj", "objective_train"))},
        "move": {k: ({kk: r(vv, 6) for kk, vv in v.items()} if isinstance(v, dict) else r(v, 5)) for k, v in mv.items()},
    }


def arm_data(a):
    perf = a["performance"]
    out = {
        "key": a["key"], "name": a["display"], "short": SHORT[a["key"]], "family": a["family"],
        "sub": SUB.get(a["key"], a["family"]), "run": a["run"],
        "perf": {s: {k: r(v["all"].get(k)) for k in ("tau", "rate", "full_acc")} for s, v in perf.items()},
        "cats": {c: r(v["tau"], 3) for c, v in perf.get("test", {}).get("categories", {}).items()},
    }
    if a.get("curve"):
        out["curve"] = [[p["update"], r(p["tau"])] for p in a["curve"]["points"]]
    c = (a.get("controls") or {}).get("summary")
    if c:
        out["own"] = r(c["own"]["tau"])
        out["controls"] = {k: [r(c[k]["vs_reference"]["delta"]), r(c[k]["vs_reference"]["lo"]),
                               r(c[k]["vs_reference"]["hi"])] for k in CONTROLS if k in c}
        out["gate"] = a.get("reading_gate")
    d = a.get("dynamism")
    if d:
        p = d["pooled"]
        out["dyn"] = {"rho": r(p["rho"]), "share": r(p["dynamic_share"]), "eta2": r(p["eta2"]),
                      "erank": r(p["erank"], 2), "k90": p["k90"], "explained": [r(x) for x in p.get("explained", [])[:8]],
                      "types": {t: r(d["types"][t]["rho"]) for t in TYPES if t in d.get("types", {})},
                      "layers": {k: r(v["rho"]) for k, v in sorted(d.get("layers", {}).items())}}
        pc = d.get("parameter_counts", {})
        out["params"] = {k: v for k, v in pc.items()}
    k = (a.get("knockouts") or {}).get("summary")
    if k:
        out["ko"] = {n: [r(v["vs_own"]["delta"]), r(v["vs_own"]["lo"]), r(v["vs_own"]["hi"])]
                     for n, v in k.items() if "vs_own" in v}
    w = a.get("wandb") or {}
    if w.get("summary"):
        out["cost"] = {"s": r(w["summary"].get("gpu_compute_seconds_median"), 3),
                       "ms": r(w["summary"].get("gen_ms_median"), 1), "peak": r(w["summary"].get("peak_gib"), 1),
                       "clip": r(w["summary"].get("clipped_mean"), 4), "url": w.get("url")}
    secs = (a.get("cost") or {}).get("train_seconds")
    if secs:
        out.setdefault("cost", {})["hours"] = r(secs / 3600, 2)
    ph = posthoc(a["key"])
    if ph:
        out["posthoc"] = ph
    if a["family"] == "contrastive":
        s = w.get("series", {})
        out["contrastive"] = {k: thin(s[k]) for k in ("contrastive_gap_same", "contrastive_gap_cross",
                                                       "contrastive_active_frac", "contrastive_loss") if k in s}
    return out


def probes():
    out = {}
    for arm in ("attn_self", "attn_cross", "attn_crossonly"):
        d = json.loads((PROBES / f"attention_{arm}.json").read_text())
        out[arm] = {"types": d["module_types"], "tokens": d["condition_tokens"],
                    "share": [[r(x / sum(row)) for x in row] for row in d["to_condition_mean"]],
                    "mass_per_block": [r(x) for x in d["condition_mass_per_block"]],
                    "own_key": [r(x) for x in (d.get("coordination") or {}).get("own_key_share_per_block", [])]}
    d = json.loads((PROBES / "denoise_denoise.json").read_text())
    out["denoise"] = {"seed_spread": r(d["seed_spread_rel_mean"]), "across_rho": r(d["across_prompt_rho"]),
                      "tau": {k: r(v) for k, v in d["tau"].items()}}
    d = json.loads((PROBES / "hyperconv_hyperconv.json").read_text())
    out["hyperconv"] = {"rows": d["rows"], "tau_own": r(d["tau_own"]),
                        "zeroed": {k: r(v["delta"]) for k, v in d["zeroed"].items()},
                        "act": {k: r(v, 2) for k, v in d["activation_rms"].items()}}
    for arm in ("conv1d", "conv2d"):
        d = json.loads((PROBES / f"film_{arm}.json").read_text())
        out[arm] = {"gamma": [r(b["gamma"]["std_over_mean_abs"]) for b in d["blocks"]],
                    "beta": [r(b["beta"]["std_over_mean_abs"]) for b in d["blocks"]],
                    "erank": [r(b["conv"]["erank"], 1) for b in d["blocks"]]}
    d = json.loads((PROBES / "mlp_mlp.json").read_text())
    out["mlp"] = {"rel_var_mean": r(d["rel_var_mean"], 5)}
    return out


def smoke():
    """Round 1 (multiplier 1) vs round 2 (1/32) for M, plus the M probes: evidence for PLAN §10 I-14."""
    out = {}
    for name, path in (("M_round1", SMOKE / "v1/metrics_mlp.jsonl"), ("M_round2", SMOKE / "metrics_mlp.jsonl"),
                       ("M_lr5e-5", SMOKE / "v1/metrics_probe_lr.jsonl"), ("M_x1/32_200", SMOKE / "v1/metrics_probe_um.jsonl")):
        if path.exists():
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            out[name] = {"grad": [[x["optimizer_step"], r(x["train/grad_norm"], 3)] for x in rows],
                         "clipped": r(sum(x["train/gradient_clipped"] for x in rows) / len(rows), 3)}
    return out


def main():
    report = json.loads(REPORT.read_text())
    arms = [arm_data(a) for a in report["arms"]]
    diffs = []
    for name, v in report["diffs"].items():
        _, split, pair = name.split("/", 2)
        if split not in ("test", "ood", "validation") or " − " not in pair:
            continue
        a, b = pair.split(" − ", 1)
        t = v["all"]
        diffs.append({"a": a, "b": b, "split": split, "d": r(t["d_tau"]), "lo": r(t["ci_tau"][0]), "hi": r(t["ci_tau"][1])})
    analysis = json.loads((ROOT / "output/dflash-lora/backbones/report/analysis.json").read_text())
    for split in ("validation", "test", "ood"):  # reference-vs-reference pairs (short key style in analysis.py)
        for a, b in (("24K generator", "static"), ("24K AMB", "static"), ("24K AMB", "generator")):
            v = analysis["diffs"].get(f"newmix/{split}/{a} − {b}")
            if v:
                t = v["all"]
                diffs.append({"a": a, "b": b, "split": split, "d": r(t["d_tau"]), "lo": r(t["ci_tau"][0]),
                              "hi": r(t["ci_tau"][1])})
    labels = {a["label"]: a["key"] for a in report["arms"]}
    labels.update({"24K generator": "big", "24K AMB": "amb", "24K full FT": "fullft", "static": "static",
                   "generator": "big", "base": "base"})
    for d in diffs:
        d["ka"], d["kb"] = labels.get(d["a"]), labels.get(d["b"])
    data = {"generated": report["generated"], "arms": arms, "diffs": [d for d in diffs if d["ka"] and d["kb"]],
            "probes": probes(), "smoke": smoke()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    # index.html = template with the data inlined ("</" escaped so the JSON cannot close the script tag).
    template = (OUT.parent / "template.html").read_text()
    inline = OUT.read_text().replace("</", "<\\/")
    (OUT.parent / "index.html").write_text(template.replace("/*DATA*/", inline))
    print(f"{OUT} {OUT.stat().st_size / 1024:.0f} KiB; diffs {len(data['diffs'])}; index.html written")


if __name__ == "__main__":
    main()
