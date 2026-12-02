"""AMB rank sweep page: compacts output/dflash-lora/amb_rank/aggregate.json into the page data and writes
reporting/dflash/pages/amb_rank/index.html from template.html (data inlined between the DATA markers).

    .venv/bin/python scripts/dflash_port/amb_rank/build_page.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AGG = ROOT / "output/dflash-lora/amb_rank/aggregate.json"
PAGE = ROOT / "reporting/dflash/pages/amb_rank"
ROLES = ("reading", "trunk", "writing", "static")
SPLITS = ("validation", "test", "ood")


def r(x, n=5):
    return None if x is None else round(float(x), n)


def ci(c):
    return {s: [r(c[s]["delta_tau"], 4), r(c[s]["tau_ci"][0], 4), r(c[s]["tau_ci"][1], 4),
                r(c[s]["delta_full_acc"], 5), r(c[s]["full_acc_ci"][0], 5), r(c[s]["full_acc_ci"][1], 5)]
            for s in SPLITS if s in c}


def arm(key, a, comps, bestval):
    out = {"rank": a["rank"], "name": a["name"]}
    out["q"] = None if a["quality"] is None else {s: [r(a["quality"][s]["tau"], 4), r(a["quality"][s]["full_acc"], 5)]
                                                    for s in SPLITS}
    out["vs_static"] = ci(comps[f"{key}__vs__static_r64"]) if f"{key}__vs__static_r64" in comps else None
    out["vs_amb"] = ci(comps[f"{key}__vs__amb_r64"]) if f"{key}__vs__amb_r64" in comps else None
    cv = a["curve"]
    out["curve"] = [[p["update"], r(p["eal"], 4), r(p["full_acc"], 5)] for p in cv["points"]]
    out["best"] = [cv["best"]["update"], r(cv["best"]["eal"], 4), r(cv["best"]["full_acc"], 5)]
    out["cost"] = a["cost"] and {k: r(v, 3) for k, v in a["cost"].items()}
    out["params"] = a.get("params")
    g = a.get("gendiag")
    if g:
        out["probes"] = [[p["update"], r(p["dyn_ratio"] / (1 - p["dyn_ratio"]) if p["dyn_ratio"] is not None else None),
                          r(p["eta2"], 4), r(p["effective_rank"], 4), r(p.get("centroid_accuracy"), 4)]
                         for p in g["probes"]]
        out["windows"] = [[w["last"]] + [r(w["rel_step"].get(k), 7) for k in ROLES] + [r(w["reading_over_writing"], 4)]
                          + [r(w["roles"].get(k, {}).get("trapezoid"), 6) for k in ROLES] for w in g["windows"]]
        out["lca"] = {k: r(v["trapezoid"], 5) for k, v in g["lca_totals"].items()}
        out["groups"] = g["groups"]
    c = a.get("controls")
    if c:
        out["controls"] = {k: [r(v["tau"], 4)] + ([r(v["delta"], 4), r(v["ci"][0], 4), r(v["ci"][1], 4)] if "delta" in v else [])
                           for k, v in c.items()}
    p = a.get("posthoc")
    if p:
        cap, pi, la, mv = p["rho_capacity"], p["prompt_info"], p["loss_attribution"], p["movement"]
        out["posthoc"] = {
            "rho": {t[0]: r(v["rho"], 6) for t, v in ((k, v) for k, v in cap["per_type"].items())},
            "pr": {t[0]: r(v["pr"], 4) for t, v in cap["per_type"].items()},
            "pr_pooled": r(cap["pr_pooled"], 4), "available": cap["available"], "util": r(cap["utilisation_pooled"], 6),
            "gaps": {k: r(pi[f"gap_{k}"], 6) for k in ("same", "cross", "null")}, "loss_own": r(pi["loss_own"], 5),
            "cond_pr": r(pi["condition"]["pr"], 4), "centroid": r(pi["condition"]["centroid_accuracy"], 4),
            "tau_init": r(la["tau_validation"]["init"], 4), "tau_final": r(la["tau_validation"]["final"], 4),
            "shap_tau": {k: r(la["tau_validation"]["attribution"][k], 5) for k in ROLES},
            "alone_tau": {k: r(la["tau_validation"]["alone"][k], 5) for k in ROLES},
            "obj_init": r(la["objective_train"]["init"], 5), "obj_final": r(la["objective_train"]["final"], 5),
            "shap_obj": {k: r(la["objective_train"]["attribution"][k], 6) for k in ROLES},
            "update_ratio": {k: r(mv[k]["update_ratio"], 6) for k in ROLES},
            "moved_ratio": {k: r(mv[k]["moved_ratio"], 6) for k in ROLES},
            "numel": {k: mv[k]["numel"] for k in ROLES},
            "rw_update": r(mv["reading_over_writing_update_ratio"], 5),
        }
    if key in bestval:
        out["bestval"] = bestval[key]
    return out


def main():
    agg = json.loads(AGG.read_text())
    bestval = agg.get("bestval", {})
    data = {"arms": {k: arm(k, a, agg["comparisons"], bestval) for k, a in agg["arms"].items()},
            "resamples": agg["resamples"], "missing": agg["missing"],
            "adjacent": {k: {s: [r(c[s]["delta_tau"], 4), r(c[s]["tau_ci"][0], 4), r(c[s]["tau_ci"][1], 4)] for s in SPLITS}
                         for k, c in agg.get("adjacent", {}).items()}}
    blob = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(json.dumps(data, indent=1))
    tpl = (PAGE / "template.html").read_text()
    a, b = "/*DATA*/", "/*END*/"
    i, j = tpl.index(a) + len(a), tpl.index(b)
    (PAGE / "index.html").write_text(tpl[:i] + blob + tpl[j:])
    print(f"wrote {PAGE / 'index.html'} ({len(blob) / 1024:.0f} KiB data)")


if __name__ == "__main__":
    main()
