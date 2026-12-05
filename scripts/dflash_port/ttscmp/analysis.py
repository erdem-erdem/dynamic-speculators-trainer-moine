"""TTSCMP analysis (2026-12-05): Test-Time Speculation (harness, base drafter, the authors' bs = 1 settings) against
the base drafter and every trained drafter, paired on the same rows; plus the live table (their server).

    .venv/bin/python scripts/dflash_port/ttscmp/tts_harness.py merge --out output/dflash-lora/ttscmp/eval/tts_base
    .venv/bin/python scripts/dflash_port/ttscmp/analysis.py [--resamples 2000]

Splits and sources:
    lhnewmix, lhood  the 2,210 drift-page rows; models from output/dflash-lora/ttscmp/eval/<model>/<split>/P<P>_recompute
    test             the 600-row held-out thinking test; models from output/dflash-lora/lhtrain/eval/<model>/test/...
TTS rows: output/dflash-lora/ttscmp/eval/tts_base/<split>/P0_tts-lk-lr1e-05-s1/rows.json. A split cut by the deadline
(PLAN §9) holds a pseudo-random subset of rows; every cell of the split is restricted to the rows TTS holds, so all
comparisons are paired. Metrics, bootstrap (stratified by category) and AUG as in lhtrain/analysis.py (imported).
Writes output/dflash-lora/ttscmp/analysis/analysis.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lhtrain"))
import analysis as LA  # noqa: E402  (lhtrain/analysis.py)

ROOT = HERE.parents[2]
TTSCMP = ROOT / "output/dflash-lora/ttscmp"
LHTRAIN = ROOT / "output/dflash-lora/lhtrain/eval"
OUT = TTSCMP / "analysis"
TTS_DIR = "P0_tts-lk-lr1e-05-s1"
MODELS = {  # name: (eval dir, periods)
    "base": ("base", (0,)),
    "static102k": ("static102k", (0,)),
    "amb102k": ("amb102k", (0, 256)),
    "A1 AMB window": ("a1_amb_window", (0, 256)),
    "A2 static": ("a2_static", (0,)),
    "A3 AMB last": ("a3_amb_last", (0, 256)),
    "A4 big window": ("a4_big_window", (0, 256)),
    "A5 big last": ("a5_big_last", (0, 256)),
}
SPLITS = ("lhnewmix", "lhood", "test")
LEN_EDGES = (0, 2048, 4096, 8192, 16384, 10 ** 9)
CAP = 32768


def model_rows(split, d, period):
    split = split.split("/")[0]
    root = TTSCMP / "eval" if split != "test" else LHTRAIN
    f = root / d / split / f"P{period}_recompute" / "rows.json"
    return json.loads(f.read_text()) if f.exists() else None


def subset(rows, ids):
    return [r for r in rows if r["id"] in ids]


def reasoning_tau(rows):
    s = sum(v[0] for r in rows for v in r["bins"]["reasoning"].values())
    n = sum(v[1] for r in rows for v in r["bins"]["reasoning"].values())
    return s / n if n else float("nan")


def by_length(tts, base):
    """Pooled τ (all blocks) of TTS and base per answer-length bucket, same rows."""
    b = {r["id"]: r for r in base}
    out = []
    for lo, hi in zip(LEN_EDGES[:-1], LEN_EDGES[1:]):
        rs = [r for r in tts if lo <= r["resp_len"] < hi]
        if not rs:
            continue
        t = sum(r["tau_sum"] for r in rs) / sum(r["blocks"] for r in rs)
        o = sum(b[r["id"]]["tau_sum"] for r in rs) / sum(b[r["id"]]["blocks"] for r in rs)
        out.append({"lo": lo, "hi": None if hi == LEN_EDGES[-1] else hi, "rows": len(rs), "tts": t, "base": o,
                    "d": t - o})
    return out


def by_cap(tts, base, cap=32768):
    """TTS − base on rows whose answer hit the length cap (no end of answer: often a repetition loop) vs the rest."""
    b = {r["id"]: r for r in base}
    out = {}
    for name, keep in (("capped", lambda r: r["resp_len"] >= cap), ("finished", lambda r: r["resp_len"] < cap)):
        rs = [r for r in tts if keep(r)]
        if rs:
            t = sum(r["tau_sum"] for r in rs) / sum(r["blocks"] for r in rs)
            o = sum(b[r["id"]]["tau_sum"] for r in rs) / sum(b[r["id"]]["blocks"] for r in rs)
            out[name] = {"rows": len(rs), "blocks": sum(r["blocks"] for r in rs), "tts": t, "base": o, "d": t - o}
    return out


def live_curves(bin_size=2048):
    """AL by output length per arm (their Fig. 5), pooled over benchmarks and per benchmark, with the authors'
    `examples/tts/accept_length_curve.py:binned_accept_length` (imported from the read-only clone), over the
    requests named <arm>-<benchmark>-<idx>-* (the warm-up and unnamed requests are left out, as their --prefix)."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(
        "accept_length_curve", "/workspace/yusuf/dyn-spec/external/tts/repo/examples/tts/accept_length_curve.py")
    alc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alc)
    out = {}
    for arm in ("baseline", "tts_s1"):
        files = sorted((TTSCMP / "live/runs_n8/accept" / arm).glob(f"{arm}-*.txt"))
        groups = {"all": files}
        for f in files:
            groups.setdefault(f.name.split("-")[1], []).append(f)
        for g, fs in groups.items():
            rows = alc.binned_accept_length([alc.read_rounds(str(f)) for f in fs], bin_size)
            out.setdefault(g, {})[arm] = [{"bin": b, "requests": n, "tokens": t, "rounds": r, "al": t / r}
                                         for b, n, t, r in rows]
    return out


def live_table():
    """Per benchmark × arm: answers, AL (completion tokens / verify rounds, pooled), mean per-request AL, tok/s."""
    d = TTSCMP / "live/runs_n8/qwen3-8b_dflash"
    out = {}
    for f in sorted(d.glob("*__*.jsonl")):
        bench, arm = f.stem.split("__")
        rs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        if not rs:
            continue
        tok = sum(r["completion_tokens"] for r in rs)
        out.setdefault(bench, {})[arm] = {
            "n": len(rs), "al": tok / max(1, sum(r["spec_verify_ct"] for r in rs)),
            "al_mean": float(np.mean([r["al"] for r in rs])), "tok_s": tok / sum(r["latency_s"] for r in rs),
            "tokens": tok, "idx": sorted(r["prompt_idx"] for r in rs)}
    # paired on the prompts both arms finished
    for bench, arms in out.items():
        if {"baseline", "tts_s1"} <= set(arms):
            both = sorted(set(arms["baseline"]["idx"]) & set(arms["tts_s1"]["idx"]))
            rows = {a: {json.loads(x)["prompt_idx"]: json.loads(x) for x in
                        (d / f"{bench}__{a}.jsonl").read_text().splitlines() if x.strip()} for a in arms}
            al = {a: sum(rows[a][i]["completion_tokens"] for i in both) /
                  max(1, sum(rows[a][i]["spec_verify_ct"] for i in both)) for a in ("baseline", "tts_s1")}
            arms["paired"] = {"n": len(both), "baseline": al["baseline"], "tts_s1": al["tts_s1"],
                              "gain_pct": 100 * (al["tts_s1"] / al["baseline"] - 1) if both else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    out = {"cells": {}, "pairs": {}, "by_length": {}, "coverage": {}, "resamples": args.resamples, "bin": LA.BIN,
           "horizons": LA.HORIZONS}
    for split, only_finished in [(s, o) for s in SPLITS for o in (False, True)]:
        f = TTSCMP / "eval/tts_base" / split / TTS_DIR / "rows.json"
        if not f.exists():
            print(f"{split}: no TTS rows")
            continue
        tts = json.loads(f.read_text())
        if only_finished:  # "<split>/finished": rows whose answer ended below the 32K cap (no capped loops)
            tts = [r for r in tts if r["resp_len"] < CAP]
            split = f"{split}/finished"
        rows = {"TTS@P0": tts}
        for name, (d, periods) in MODELS.items():
            for period in periods:
                r = model_rows(split, d, period)
                if r is not None:
                    rows[f"{name}@P{period}"] = r
        ids = set.intersection(*({r["id"] for r in v} for v in rows.values()))
        total = len(rows["base@P0"]) if "base@P0" in rows else None
        opt = {}
        for r in tts:
            opt[r.get("optimizer", "?")] = opt.get(r.get("optimizer", "?"), 0) + 1
        out["coverage"][split] = {"tts_rows": len(tts), "paired_rows": len(ids), "split_rows": total,
                                  "tts_tokens": sum(r["resp_len"] for r in tts), "optimizer": opt,
                                  "nonfinite_updates": sum(r.get("nonfinite_updates", 0) for r in tts)}
        cells = {k: LA.Cell(subset(v, ids)) for k, v in rows.items()}
        base = cells.get("base@P0")
        out["cells"][split] = {}
        for k, c in cells.items():
            desc = LA.describe(c, base)
            desc["reasoning_drift_page"] = reasoning_tau(subset(rows[k], ids))
            out["cells"][split][k] = desc
        w = LA.weights(cells["TTS@P0"], args.resamples)
        for k in cells:
            if k == "TTS@P0":
                continue
            a, b = ("TTS@P0", k) if k == "base@P0" else (k, "TTS@P0")
            r = LA.compare(cells[a], cells[b], w)
            if r is not None:
                out["pairs"].setdefault(f"{a} vs {b}", {})[split] = r
        if "base@P0" in rows:
            out["by_length"][split] = by_length(subset(tts, ids), subset(rows["base@P0"], ids))
            out.setdefault("by_cap", {})[split] = by_cap(subset(tts, ids), subset(rows["base@P0"], ids))
        cov = out["coverage"][split]
        print(f"\n## {split}: {cov['paired_rows']} paired rows (TTS {cov['tts_rows']} of {cov['split_rows']}), "
              f"optimizer {cov['optimizer']}")
        for k, v in out["cells"][split].items():
            augs = " ".join(f"{v.get(f'aug{t // 1024}k', float('nan')):+.3f}" for t in LA.HORIZONS)
            print(f"{k:22s} τ {v['pooled']:.3f}  reasoning {v['reasoning']:.3f}  AUG vs base {augs}")
        for pair, data in out["pairs"].items():
            if split in data:
                p = data[split]
                print(f"{pair:34s} Δτ {p['pooled']['d']:+.3f} [{p['pooled']['ci'][0]:+.3f}, {p['pooled']['ci'][1]:+.3f}]"
                      f"  Δ reasoning {p['reasoning']['d']:+.3f}  Δ AUG32K {p['aug32k']['d']:+.3f}")
        for b in out["by_length"].get(split, []):
            print(f"  len [{b['lo']}, {b['hi']}): {b['rows']:4d} rows  TTS {b['tts']:.3f}  base {b['base']:.3f}  Δ {b['d']:+.3f}")
        for name, c in out.get("by_cap", {}).get(split, {}).items():
            print(f"  {name}: {c['rows']} rows, {c['blocks']} blocks  TTS {c['tts']:.3f}  base {c['base']:.3f}  Δ {c['d']:+.3f}")
    out["live"] = live_table()
    out["live_curves"] = live_curves()
    print("\n## live (their server, 8 prompts per benchmark)")
    for bench, arms in out["live"].items():
        p = arms.get("paired")
        print(f"{bench:24s} " + "  ".join(f"{a} n={v['n']} AL {v['al']:.3f} {v['tok_s']:.0f} tok/s"
                                          for a, v in arms.items() if a != "paired")
              + (f"  paired n={p['n']}: {p['baseline']:.3f} → {p['tts_s1']:.3f} ({p['gain_pct']:+.1f} %)" if p else ""))
    calib = TTSCMP / "analysis/calib.json"
    if calib.exists():
        out["calib"] = json.loads(calib.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
