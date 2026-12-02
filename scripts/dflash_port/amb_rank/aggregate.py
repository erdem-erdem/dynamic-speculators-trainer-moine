"""AMB rank sweep (2026-12-01): one JSON + Markdown tables + plot over all ranks and the two references.

    .venv/bin/python scripts/dflash_port/amb_rank/aggregate.py [--resamples 10000] [--allow-missing]

Per arm (AMB r 4 … 1024, AMB r64 reference, static r64 reference):
- validation curve (metrics.json, every 500 updates: full_acc and EAL of the production context), best / final;
- validation (variant coef-2_donor-correct, as compare_arms.py), test and OOD v4: macro τ / full_acc over categories
  (OOD: over benchmarks), with paired bootstrap 95 % CIs (stratified by category, same resample for both arms)
  against AMB r64 and static r64 — the compare_arms.py definitions, vectorised;
- parameter counts (GENDIAG meta groups), wall-clock, s/update, peak GPU memory (timing.json);
- reading controls (controls.py summaries) and "Where the learning went" (posthoc_dynamics.py);
- GENDIAG over training: probe ΔW geometry (dyn_ratio = between-row share of ΔW energy, η², effective rank) every
  250 updates, and the per-update trajectory windows (loss-change allocation per role, reading/writing step ratio).
Writes output/dflash-lora/amb_rank/aggregate.json, aggregate.md, quality_vs_rank.png.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/dflash_port"))
from compare_arms import load_rows  # noqa: E402

RUNS = Path("/workspace/yusuf/runs/dflash/newmix100k")
GENDIAG = Path("/workspace/yusuf/runs/amb_rank/gendiag")
BESTVAL = Path("/workspace/yusuf/runs/amb_rank/bestval")
OUT = ROOT / "output/dflash-lora/amb_rank"
RANKS = (4, 8, 16, 32, 128, 256, 512, 1024)
REFS = {
    "amb_r64": ("newmix100k-amb-attn-r64-3ep-kl-pt256", 64),
    "static_r64": ("newmix100k-static-lora-attn-r64-3ep-kl", 64),
}
SPLITS = ("validation", "test", "ood")
VARIANT = "coef-2_donor-correct"
ROLE = {  # GENDIAG groups -> protocol roles (posthoc_dynamics.LEGACY_ROLE)
    "enc1": "reading", "enc2": "reading", "enc_ln": "reading", "cond1": "reading", "cond2": "reading",
    "emb": "trunk", "dec_in": "trunk", "dec_res": "trunk",
    "headM_w": "writing", "headM_b": "static", "core_A": "static", "core_B": "static",
}


def arms():
    out = {f"amb_r{r}": (f"newmix100k-amb-attn-r{r}-3ep-kl-pt256", r) for r in RANKS}
    out.update(REFS)
    return out


# ------------------------------------------------------------------ quality
def matrix(rows):
    """{category: (ids, counts[n, 4])} with columns eal_sum, eal_total, full_acc_sum, full_acc_total."""
    by = {}
    for pid, (cat, c) in rows.items():
        by.setdefault(cat, []).append((pid, [c["eal_sum"], c["eal_total"], c["full_acc_sum"], c["full_acc_total"]]))
    return {cat: ([p for p, _ in v], np.array([x for _, x in v], dtype=np.float64)) for cat, v in sorted(by.items())}


def macro(m):
    tau = np.mean([c[:, 0].sum() / c[:, 1].sum() for _, c in m.values()])
    acc = np.mean([c[:, 2].sum() / c[:, 3].sum() for _, c in m.values()])
    return {"tau": float(tau), "full_acc": float(acc)}


def paired_ci(ma, mb, resamples, seed=0):
    """Δ(a − b) macro τ / full_acc with a stratified paired bootstrap (rows matched by id)."""
    rng = np.random.default_rng(seed)
    dt = np.zeros(resamples)
    da = np.zeros(resamples)
    cats = sorted(ma)
    if sorted(mb) != cats:
        raise ValueError("arms cover different categories")
    for cat in cats:
        ida, ca = ma[cat]
        idb, cb = mb[cat]
        order = {p: i for i, p in enumerate(idb)}
        if set(order) != set(ida):
            raise ValueError(f"rows differ in {cat}")
        cb = cb[[order[p] for p in ida]]
        idx = rng.integers(0, len(ida), size=(resamples, len(ida)))
        sa, sb = ca[idx].sum(1), cb[idx].sum(1)  # resamples × 4
        dt += sa[:, 0] / sa[:, 1] - sb[:, 0] / sb[:, 1]
        da += sa[:, 2] / sa[:, 3] - sb[:, 2] / sb[:, 3]
    dt /= len(cats)
    da /= len(cats)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
    return {"tau_ci": q(dt), "full_acc_ci": q(da)}


def quality(run, resamples):
    rows = {s: matrix(load_rows(run, s, VARIANT)) for s in SPLITS}
    return rows, {s: macro(m) for s, m in rows.items()}


# ------------------------------------------------------------------ training
def curve(run):
    m = json.loads(next(run.glob("pretraining/*/metrics.json")).read_text())
    pts = [{"update": h["update"], "full_acc": h["contexts"]["1"]["full_acc"], "eal": h["contexts"]["1"]["eal"]} for h in m]
    best = max(pts, key=lambda p: p["full_acc"])
    return {"points": pts, "best": best, "final": pts[-1]}


def cost(run):
    rec = json.loads((run / "run_record_train.json").read_text())
    t = json.loads(next(run.glob("pretraining/*/timing.json")).read_text())
    upd = [x["train/update_seconds"] for x in t if x["update"] > 10]
    return {
        "train_hours": (rec["finished"] - rec["started"]) / 3600,
        "s_per_update_mean": float(np.mean(upd)) if upd else None,
        "s_per_update_median": float(np.median(upd)) if upd else None,
        "peak_gpu_allocated_gib": max(x["train/gpu_peak_allocated_bytes"] for x in t) / 2**30,
        "peak_gpu_reserved_gib": max(x["train/gpu_peak_reserved_bytes"] for x in t) / 2**30,
        "peak_host_rss_gib": max(x["train/host_peak_rss_bytes"] for x in t) / 2**30,
        "updates": rec["outcome"]["updates"],
    }


def gendiag(rank):
    path = GENDIAG / f"r{rank}" / "diag.jsonl"
    if not path.exists():
        return None
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    meta = [x for x in lines if x["kind"] == "meta"]
    groups = meta[-1]["groups"] if meta else {}
    probes = []
    for x in lines:
        if x["kind"] == "step" and "probe" in x:
            v = x["probe"]["val"]
            probes.append({
                "update": x["update"], "dyn_ratio": v["dW"].get("dyn_ratio"), "eta2": v["dW"].get("eta2"),
                "effective_rank": v["dW"].get("effective_rank"), "mean_norm": v["dW"].get("mean_norm"),
                "centroid_accuracy": v["dW"].get("centroid_accuracy"), "cos_gap": v["dW"].get("cos_gap"),
                "M_spread": v.get("M", {}).get("spread"), "z_eta2": v.get("z", {}).get("eta2"),
                "zgrad_shared": x.get("zgrad", {}).get("shared_share"),
            })
    windows = []
    for x in lines:
        if x["kind"] != "window":
            continue
        role = {}
        for g, v in x["groups"].items():
            e = role.setdefault(ROLE.get(g, g), {"trapezoid": 0.0, "in_batch": 0.0, "next_batch": 0.0,
                                                 "step_sq": 0.0, "param_sq": 0.0, "rel_step_num": 0.0})
            e["trapezoid"] += v["trapezoid"]
            e["in_batch"] += v["in_batch"]
            e["next_batch"] += v["next_batch"]
        rel = {}
        for g, v in x["groups"].items():  # parameter-weighted mean relative step per role
            r_ = ROLE.get(g, g)
            rel.setdefault(r_, [0.0, 0.0])
            rel[r_][0] += v["rel_step_mean"] * v["param_norm"]
            rel[r_][1] += v["param_norm"]
        rs = {k: (a / b if b else None) for k, (a, b) in rel.items()}
        windows.append({
            "last": x["last"], "updates": x["updates"], "roles": role, "rel_step": rs,
            "reading_over_writing": (rs.get("reading") / rs["writing"]) if rs.get("reading") and rs.get("writing") else None,
        })
    totals = {}
    for w in windows:
        for r_, e in w["roles"].items():
            t = totals.setdefault(r_, {"trapezoid": 0.0, "in_batch": 0.0, "next_batch": 0.0})
            for k in t:
                t[k] += e[k]
    return {"groups": groups, "probes": probes, "windows": windows, "lca_totals": totals}


def controls(rank):
    path = OUT / "controls" / f"controls_r{rank}.json" if rank != 64 else ROOT / "output/dflash-lora/amb/controls/controls_100k.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())["summary"]
    return {k: {"tau": v["tau"], **({"delta": v["vs_reference"]["delta"], "ci": [v["vs_reference"]["lo"], v["vs_reference"]["hi"]]}
                                    if "vs_reference" in v else {})} for k, v in s.items()}


def posthoc(rank):
    path = OUT / "posthoc" / f"posthoc_r{rank}.json"
    return json.loads(path.read_text()) if path.exists() else None


def param_counts(rank, groups):
    heads = 4 * (256 + 1) * rank * rank
    ab = 133_120 * rank
    trunk = sum(v for g, v in groups.items() if ROLE.get(g) in ("reading", "trunk")) if groups else None
    return {"M_heads": heads, "A_B": ab, "trunk": trunk, "total": (heads + ab + trunk) if trunk else None,
            "per_prompt_values": 20 * rank * rank}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    result, rows, missing = {"arms": {}, "comparisons": {}}, {}, []
    for key, (name, rank) in arms().items():
        run = RUNS / name
        try:
            rows[key], q = quality(run, args.resamples)
            entry = {"name": name, "rank": rank, "quality": q, "curve": curve(run), "cost": cost(run)}
        except (FileNotFoundError, StopIteration, ValueError, KeyError, IndexError) as exc:
            if not args.allow_missing:
                raise
            missing.append(f"{key}: {exc}")
            if key.startswith("amb_r") and key != "amb_r64":  # in progress: live curve + GENDIAG only
                try:
                    g = gendiag(rank)
                    result["arms"][key] = {"name": name, "rank": rank, "quality": None, "curve": curve(run),
                                           "cost": None, "gendiag": g, "controls": None, "posthoc": None,
                                           "params": param_counts(rank, (g or {}).get("groups", {}))}
                except (FileNotFoundError, StopIteration, ValueError, KeyError):
                    pass
            continue
        if key.startswith("amb_r"):
            g = gendiag(rank) if key != "amb_r64" else None
            entry.update({"gendiag": g, "controls": controls(rank), "posthoc": posthoc(rank),
                          "params": param_counts(rank, (g or {}).get("groups", {}))})
        result["arms"][key] = entry
    for key in rows:
        for ref in ("amb_r64", "static_r64"):
            if key == ref or ref not in rows:
                continue
            result["comparisons"][f"{key}__vs__{ref}"] = {
                s: {"delta_tau": result["arms"][key]["quality"][s]["tau"] - result["arms"][ref]["quality"][s]["tau"],
                    "delta_full_acc": result["arms"][key]["quality"][s]["full_acc"] - result["arms"][ref]["quality"][s]["full_acc"],
                    **paired_ci(rows[key][s], rows[ref][s], args.resamples)}
                for s in SPLITS
            }
    ladder = [k for k in ("amb_r4", "amb_r8", "amb_r16", "amb_r32", "amb_r64", "amb_r128", "amb_r256", "amb_r512",
                          "amb_r1024") if k in rows]
    result["adjacent"] = {  # each rank vs the next lower one (does doubling r still help?)
        f"{hi}__vs__{lo}": {
            s: {"delta_tau": result["arms"][hi]["quality"][s]["tau"] - result["arms"][lo]["quality"][s]["tau"],
                **paired_ci(rows[hi][s], rows[lo][s], args.resamples)} for s in SPLITS}
        for lo, hi in zip(ladder, ladder[1:])}
    result["bestval"] = {}
    for key, (name, rank) in arms().items():  # test / OOD at the best-validation snapshot (bestval_eval.sh)
        a = result["arms"].get(key)
        if not a or a["quality"] is None or key in REFS:
            continue
        u = a["curve"]["best"]["update"]
        run = BESTVAL / f"u{u:05d}" / "newmix100k" / name
        if u == a["curve"]["final"]["update"] or not run.exists():
            continue
        try:
            b = {s: matrix(load_rows(run, s, VARIANT)) for s in ("test", "ood")}
        except (FileNotFoundError, StopIteration, ValueError, KeyError, IndexError) as exc:
            missing.append(f"bestval {key}: {exc}")
            continue
        entry = {"update": u}
        for s in ("test", "ood"):
            q = macro(b[s])
            c = paired_ci(b[s], rows[key][s], args.resamples)
            entry[s] = q["tau"]
            entry[f"{s}_full_acc"] = q["full_acc"]
            entry[f"{s}_vs_final"] = [q["tau"] - a["quality"][s]["tau"], *c["tau_ci"]]
            if "static_r64" in rows:
                cs = paired_ci(b[s], rows["static_r64"][s], args.resamples)
                entry[f"{s}_vs_static"] = [q["tau"] - result["arms"]["static_r64"]["quality"][s]["tau"], *cs["tau_ci"]]
        result["bestval"][key] = entry
    result["missing"] = missing
    result["resamples"] = args.resamples
    (OUT / "aggregate.json").write_text(json.dumps(result, indent=1, default=float))
    write_markdown(result)
    plot(result)
    print(f"wrote {OUT / 'aggregate.json'}; missing: {missing}")


def fmt(x, n=4):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"


def write_markdown(res):
    A, C = res["arms"], res["comparisons"]
    order = [f"amb_r{r}" for r in sorted(set(RANKS) | {64})] + ["static_r64"]
    lines = ["| arm | val τ | test τ | OOD τ | Δτ test vs AMB r64 [95 % CI] | Δτ test vs static r64 [95 % CI] | best val full_acc (update) | final val full_acc | train h | s/upd | peak GPU GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        if k not in A or A[k]["quality"] is None:
            lines.append(f"| {k} | not available | | | | | | | | | |")
            continue
        a = A[k]
        q = a["quality"]
        cv = C.get(f"{k}__vs__amb_r64", {}).get("test")
        cs = C.get(f"{k}__vs__static_r64", {}).get("test")
        ci = lambda c: "–" if not c else f"{c['delta_tau']:+.3f} [{c['tau_ci'][0]:+.3f}, {c['tau_ci'][1]:+.3f}]"  # noqa: E731
        lines.append(
            f"| {k} | {fmt(q['validation']['tau'], 3)} | {fmt(q['test']['tau'], 3)} | {fmt(q['ood']['tau'], 3)} | {ci(cv)} | {ci(cs)} | "
            f"{fmt(a['curve']['best']['full_acc'])} ({a['curve']['best']['update']}) | {fmt(a['curve']['final']['full_acc'])} | "
            f"{fmt(a['cost']['train_hours'], 2)} | {fmt(a['cost']['s_per_update_mean'], 2)} | {fmt(a['cost']['peak_gpu_allocated_gib'], 1)} |")
    (OUT / "aggregate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(res):
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("matplotlib not available: no plot")
        return
    A = res["arms"]
    ks = sorted((a["rank"], k) for k, a in A.items() if k.startswith("amb_r") and a["quality"] is not None)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, s in zip(axes, SPLITS, strict=True):
        xs = [r for r, _ in ks]
        ys = [A[k]["quality"][s]["tau"] for _, k in ks]
        ax.plot(xs, ys, "o-", color="#3b6ea8", label="AMB")
        if "amb_r64" in A:
            ax.plot([64], [A["amb_r64"]["quality"][s]["tau"]], "s", color="#c0504d", ms=9, label="AMB r64 (reference)")
        if "static_r64" in A:
            ax.axhline(A["static_r64"]["quality"][s]["tau"], ls="--", color="#777", label="static r64")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("LoRA rank r")
        ax.set_title(f"{s}: macro τ")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "quality_vs_rank.png", dpi=140)


if __name__ == "__main__":
    main()
