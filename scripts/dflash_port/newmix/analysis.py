"""NEWMIX analysis (user mandate 2026-11-20): every number the report and the results page use, in one JSON.

    .venv/bin/python scripts/dflash_port/newmix/analysis.py [--resamples 5000]

Reads (missing runs are skipped and listed):
- offline-eval records of the NEWMIX runs (24K / 102K × static r64 / generator r64), the NEWMIX base drafter and the
  cross-evaluated Nemotron checkpoints (`compare_arms.load_rows`, per row);
- Nemotron 24K / 100K runs and their base (math10k base) on their own sets (Nemotron validation / test, OOD v3);
- training histories (`result.json`: validation τ / score per checkpoint), W&B train-loss histories (if reachable);
- the NEWMIX release (per-domain tokens, answer lengths, cap rate) and selection (row -> sub-domain / task type).
Metrics follow compare_arms.py: τ = accepted length per 16-token block incl. the bonus token; acceptance rate =
(τ - 1) / 15; category mean = macro over categories; 95 % paired bootstrap stratified by category.
Writes output/dflash-lora/newmix/analysis/analysis.json.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/dflash_port"))
import compare_arms as ca  # noqa: E402

RUNS = Path("/workspace/yusuf/runs/dflash")
OUT = ROOT / "output/dflash-lora/newmix/analysis"
REL = ROOT / "datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0001-102k"
CATS = ["math", "code", "science", "chat", "roleplay", "formal"]
NEWMIX = {  # label: (run dir, eval name)
    "base": (RUNS / "newmix24k/newmix24k-static-lora-attn-r64-3ep-kl", "newmix24k"),
    "24K static r64": (RUNS / "newmix24k/newmix24k-static-lora-attn-r64-3ep-kl", "newmix24k"),
    "24K generator r64": (RUNS / "newmix24k/newmix24k-generator-attn-r64-3ep-kl-pt256", "newmix24k"),
    "102K static r64": (RUNS / "newmix100k/newmix100k-static-lora-attn-r64-3ep-kl", "newmix100k"),
    "102K generator r64": (RUNS / "newmix100k/newmix100k-generator-attn-r64-3ep-kl-pt256", "newmix100k"),
    # 2026-11-21: AMB core-matrix generator (B·M(x)·A, r64) and full drafter fine-tune
    "24K AMB r64": (RUNS / "newmix24k/newmix24k-amb-attn-r64-3ep-kl-pt256", "newmix24k"),
    "102K AMB r64": (RUNS / "newmix100k/newmix100k-amb-attn-r64-3ep-kl-pt256", "newmix100k"),
    "24K full FT": (RUNS / "newmix24k/newmix24k-full-ft-3ep-kl", "newmix24k"),
    "102K full FT": (RUNS / "newmix100k/newmix100k-full-ft-3ep-kl", "newmix100k"),
}
# 2026-11-26: BACKBONES (dflash_port/backbones/PLAN.md §5): 8 token-backbone arms + 2 contrastive runs, 24K.
BACKBONES = {
    "24K bb M": "newmix24k-bb-mlp-r64-3ep-kl",
    "24K bb A1": "newmix24k-bb-attn-self-r64-3ep-kl",
    "24K bb A2": "newmix24k-bb-attn-cross-r64-3ep-kl",
    "24K bb A3": "newmix24k-bb-attn-crossonly-r64-3ep-kl",
    "24K bb D3": "newmix24k-bb-denoise-k4-r64-3ep-kl",
    "24K bb C1": "newmix24k-bb-conv1d-r64-3ep-kl",
    "24K bb C2": "newmix24k-bb-conv2d-r64-3ep-kl",
    "24K bb C3": "newmix24k-bb-hyperconv-r64-3ep-kl",
    "24K contr 0.1": "newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p1",
    "24K contr 0.05": "newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p05",
}
NEWMIX.update({label: (RUNS / "newmix24k" / name, "newmix24k") for label, name in BACKBONES.items()})
# PLAN §7.1: every arm vs static, big generator and AMB, plus the "Compared with" column of §5.
BACKBONE_PAIRS = [
    *[(arm, ref) for arm in BACKBONES for ref in ("24K static r64", "24K generator r64", "24K AMB r64")],
    ("24K bb A1", "24K bb M"), ("24K bb A2", "24K bb A1"), ("24K bb A3", "24K bb A2"), ("24K bb A3", "24K bb M"),
    ("24K bb D3", "24K bb A1"), ("24K bb C1", "24K bb A1"), ("24K bb C2", "24K bb C1"), ("24K bb C3", "24K bb M"),
    ("24K contr 0.05", "24K contr 0.1"),
]
XEVAL = {
    "Nemotron MIX24K static r32": "mix24k-static-lora-attn-r32-3ep-kl",
    "Nemotron MIX24K generator r32": "mix24k-generator-attn-r32-3ep-kl",
    "Nemotron ABL24K static r64": "abl24k-static-lora-attn-r64-2ep-kl",
    "Nemotron ABL24K generator r64": "abl24k-generator-attn-r64-2ep-kl-pt256",
    "Nemotron MIX100K static r512": "mix100k-static-lora-attn-r512-3ep-kl",
    "Nemotron MIX100K generator r64": "mix100k-generator-attn-r64-3ep-kl-pt256",
}
NEMOTRON = {  # on Nemotron's own sets
    "base": RUNS / "math10k/math10k-base",
    "MIX24K static r32 (3 ep)": RUNS / "mix24k/mix24k-static-lora-attn-r32-3ep-kl",
    "MIX24K generator r32 (3 ep)": RUNS / "mix24k/mix24k-generator-attn-r32-3ep-kl",
    "ABL24K static r64 (2 ep)": RUNS / "abl24k/abl24k-static-lora-attn-r64-2ep-kl",
    "ABL24K generator r64 (2 ep)": RUNS / "abl24k/abl24k-generator-attn-r64-2ep-kl-pt256",
    "MIX100K static r512 (3 ep)": RUNS / "mix100k/mix100k-static-lora-attn-r512-3ep-kl",
    "MIX100K generator r64 (3 ep)": RUNS / "mix100k/mix100k-generator-attn-r64-3ep-kl-pt256",
}
SPLITS = ("validation", "test", "ood")


def rows_for(run_dir, split, eval_name, base=False):
    """Per-row counts; the base drafter's records live in the base run's `base` stage."""
    run_dir = Path(run_dir)
    if base:
        files = sorted(run_dir.glob(f"offline_eval/{eval_name}/base/*.json"))
        want = [f for f in files if (f.name.count(".") == 1 if split == "validation" else f.name.endswith(f".{split}.json"))]
        if not want:
            return None
        result = json.loads(want[-1].read_text())[split]
        out = {}
        for subset, data in result["subsets"].items():
            for cohort in data["cohorts"]:
                (pid,) = cohort["primary_ids"]
                out[str(pid)] = (ca._category(subset), cohort["counts"])  # noqa: SLF001
        return out
    try:
        return ca.load_rows(run_dir, split, "coef-2_donor-correct", eval_name, "pretraining")
    except (FileNotFoundError, ValueError, IndexError):
        return None


def summary(rows, groups_by):
    """Per-group pooled stats and the macro over the groups."""
    groups = {}
    for pid, (cat, _) in rows.items():
        groups.setdefault(groups_by(pid, cat), []).append(pid)
    per = {g: ca.stats(ca.pooled(rows, keys)) | {"rows": len(keys)} for g, keys in sorted(groups.items())}
    return per


def scores(rows):
    by_cat = {}
    for pid, (cat, _) in rows.items():
        by_cat.setdefault(cat, []).append(pid)
    per = {c: ca.stats(ca.pooled(rows, k)) | {"rows": len(k)} for c, k in by_cat.items()}
    allm = ca.macro(rows, list(by_cat.values()))
    return {"categories": per, "all": allm, "rows": len(rows)}, by_cat


def paired(arm, ref, resamples, seed=0):
    """Δ (arm − ref) with 95 % CI, overall (category macro) and per category."""
    keys = sorted(ref)
    if sorted(arm) != keys:
        return None
    by_cat = {}
    for k in keys:
        by_cat.setdefault(ref[k][0], []).append(k)
    out = {}
    for scope, groups in [("all", list(by_cat.values())), *((c, [g]) for c, g in by_cat.items())]:
        a, b = ca.macro(arm, groups), ca.macro(ref, groups)
        ci = ca.bootstrap(arm, ref, groups, resamples, seed)
        out[scope] = {
            "d_tau": a["tau"] - b["tau"], "ci_tau": ci["tau"],
            "d_rate": a["rate"] - b["rate"],
            "rel_tau_pct": 100 * (a["tau"] - b["tau"]) / b["tau"],
            "rel_rate_pct": 100 * (a["rate"] - b["rate"]) / b["rate"],
            "d_full_acc": a["full_acc"] - b["full_acc"], "ci_full_acc": ci["full_acc"],
        }
    return out


def history(run_dir):
    run_dir = Path(run_dir)
    found = sorted(run_dir.glob("pretraining/*/result.json"))
    if not found:
        return None
    r = json.loads(found[-1].read_text())
    return {
        "points": [{"update": e["update"], "tau": e["contexts"]["1"]["eal"], "score": e["score"],
                    "loss": e["contexts"]["1"].get("loss"), "categories": e["categories"]} for e in r["history"]],
        "training_seconds": r.get("training_seconds"), "trainable_parameters": r.get("trainable_parameters"),
        "completed_updates": r.get("completed_updates"),
    }


def wandb_loss(run_name):
    """Train-loss history from W&B (tracking only); None if unreachable."""
    try:
        import wandb  # noqa: PLC0415

        api = wandb.Api(timeout=60)
        runs = api.runs("yusuf-erd-erdem-y-ld-z-technical-university/dyn-spec-dflash-v1",
                        filters={"display_name": {"$regex": run_name}})
        for run in runs:
            keys = [k for k in run.summary.keys() if "loss" in k.lower() and "train" in k.lower()]
            if not keys:
                keys = [k for k in run.summary.keys() if k.lower().endswith("loss")]
            if not keys:
                continue
            hist = run.scan_history(keys=["_step", keys[0]])
            pts = [(h["_step"], h[keys[0]]) for h in hist if h.get(keys[0]) is not None]
            return {"key": keys[0], "run": run.name, "url": run.url, "points": pts[:: max(1, len(pts) // 400)]}
    except Exception as error:  # noqa: BLE001 -- optional source
        return {"error": repr(error)[:300]}
    return None


def data_stats():
    sel = pd.read_parquet(REL / "selection.parquet", columns=["primary_id", "category", "membership", "sub_domain",
                                                               "task_type", "domain", "source_split", "subset_id"])
    meta = sel.set_index("primary_id")
    recs = []
    for f in sorted(REL.glob("*/*/train.parquet")):
        t = pq.read_table(f, columns=["primary_id", "seq_len", "prompt_length", "metadata"]).to_pandas()
        t["finish"] = t.metadata.map(lambda m: json.loads(m)["finish_reason"])
        recs.append(t.drop(columns=["metadata"]))
    d = pd.concat(recs).merge(sel[["primary_id", "category", "sub_domain", "subset_id"]], on="primary_id")
    d["answer"] = d.seq_len - d.prompt_length
    d["k"] = d.subset_id.str[-5:].astype(int)
    out = {"pools": {}}
    for pool, kmax in (("24K", 4), ("102K", 17)):
        p = d[d.k < kmax]
        g = p.groupby("category")
        out["pools"][pool] = {
            c: {"rows": int(len(x)), "tokens": int(x.seq_len.sum()), "answer_tokens": int(x.answer.sum()),
                "prompt_median": float(x.prompt_length.median()), "answer_median": float(x.answer.median()),
                "answer_p90": float(x.answer.quantile(0.9)), "cap_rate": float((x.finish == "length").mean()),
                "sub_domains": {s: int(n) for s, n in x.sub_domain.value_counts().items()}}
            for c, x in g}
    hist = {}
    for c, x in d[d.k < 17].groupby("category"):
        counts, edges = pd.cut(x.answer, bins=[0, 128, 256, 512, 1024, 2048, 3072, 4097], right=False, retbins=True)[0].value_counts(sort=False), None
        hist[c] = [int(v) for v in counts.values]
    out["answer_hist_bins"] = [0, 128, 256, 512, 1024, 2048, 3072, 4097]
    out["answer_hist"] = hist
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=OUT / "analysis.json", help="output JSON (default: the page source)")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"missing": [], "newmix": {}, "xeval": {}, "nemotron": {}, "diffs": {}, "curves": {}, "wandb": {}}
    data, meta = data_stats()
    result["data"] = data
    sub_of = lambda pid, cat: f"{cat}/{meta.sub_domain.get(pid, '?')}"  # noqa: E731
    task_of = lambda pid, cat: f"{cat}/{meta.task_type.get(pid) or '-'}"  # noqa: E731
    rows = {}
    for label, (run, name) in NEWMIX.items():
        for split in SPLITS:
            r = rows_for(run, split, name, base=label == "base")
            if r is None:
                result["missing"].append(f"{label}/{split}")
                continue
            rows[(label, split)] = r
            s, _ = scores(r)
            if split != "ood":
                s["sub_domains"] = summary(r, sub_of)
                s["task_types"] = summary(r, task_of) if True else None
            result["newmix"].setdefault(label, {})[split] = s
    for label, name in XEVAL.items():
        for split in ("test", "ood"):
            r = rows_for(RUNS / "newmix-xeval" / name, split, "newmix-xeval")
            if r is None:
                result["missing"].append(f"xeval {label}/{split}")
                continue
            rows[(label, split)] = r
            result["xeval"].setdefault(label, {})[split] = scores(r)[0]
    nrows = {}
    for label, run in NEMOTRON.items():
        for split in SPLITS:
            r = rows_for(run, split, None, base=False) if label != "base" else None
            if label == "base":
                try:
                    r = ca.load_rows(run, split, "coef-2_donor-correct", None)
                except Exception:  # noqa: BLE001
                    r = None
            if r is None:
                result["missing"].append(f"nemotron {label}/{split}")
                continue
            nrows[(label, split)] = r
            result["nemotron"].setdefault(label, {})[split] = scores(r)[0]
    # paired differences
    def add(name, a, b, src):
        if a in src and b in src:
            d = paired(src[a], src[b], args.resamples)
            if d is not None:
                result["diffs"][name] = d
    for split in SPLITS:
        for label in NEWMIX:
            if label != "base":
                add(f"newmix/{split}/{label} − base", (label, split), ("base", split), rows)
        add(f"newmix/{split}/24K generator − static", ("24K generator r64", split), ("24K static r64", split), rows)
        add(f"newmix/{split}/102K generator − static", ("102K generator r64", split), ("102K static r64", split), rows)
        add(f"newmix/{split}/102K static − 24K static", ("102K static r64", split), ("24K static r64", split), rows)
        add(f"newmix/{split}/102K generator − 24K generator", ("102K generator r64", split), ("24K generator r64", split), rows)
        for size in ("24K", "102K"):
            for a, b in (("AMB r64", "static r64"), ("AMB r64", "generator r64"), ("full FT", "static r64"),
                         ("full FT", "generator r64"), ("full FT", "AMB r64")):
                add(f"newmix/{split}/{size} {a.split()[0] if a != 'full FT' else 'full FT'} − {b.split()[0]}",
                    (f"{size} {a}", split), (f"{size} {b}", split), rows)
        for a, b in BACKBONE_PAIRS:
            add(f"newmix/{split}/{a} − {b}", (a, split), (b, split), rows)
        add(f"newmix/{split}/102K AMB − 24K AMB", ("102K AMB r64", split), ("24K AMB r64", split), rows)
        add(f"newmix/{split}/102K full FT − 24K full FT", ("102K full FT", split), ("24K full FT", split), rows)
        for label in NEMOTRON:
            if label != "base":
                add(f"nemotron/{split}/{label} − base", (label, split), ("base", split), nrows)
    for split in ("test", "ood"):
        for label in XEVAL:
            add(f"newmix/{split}/{label} − base", (label, split), ("base", split), rows)
        for new in ("24K static r64", "24K generator r64", "102K static r64", "102K generator r64"):
            for old in ("Nemotron ABL24K static r64", "Nemotron MIX100K static r512"):
                add(f"newmix/{split}/{new} − {old}", (new, split), (old, split), rows)
    for label, (run, _) in NEWMIX.items():
        if label != "base":
            result["curves"][label] = history(run)
            result["wandb"][label] = wandb_loss(Path(run).name)
    for label, run in NEMOTRON.items():
        if label != "base":
            result["curves"][f"Nemotron {label}"] = history(run)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print("missing:", result["missing"])
    print("diffs:", len(result["diffs"]))


if __name__ == "__main__":
    random.seed(0)
    main()
