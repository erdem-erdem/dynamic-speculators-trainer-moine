"""TTSCMP P5 (V6 / V7): the harness walk on live answers against the live server's accept logs.

The harness (`tts_harness.py run --split live:<run_dir>/qwen3-8b_dflash:<arm> --target-mode exact`) walks each live answer and keeps
its per-round τ (`walk_taus`, tokens committed per round = accepted + 1). The live server logs one integer per verify
round: the number of accepted draft tokens (`<run_dir>/accept/<arm>/<rid>.txt`). Round i of one corresponds to round
i of the other as long as both accepted the same counts so far; after the first difference the rounds no longer line
up, so two measures: "prefix" = share of live rounds before the first difference; "anchors" = the walks re-align
whenever both start a round at the same answer position: share of live rounds whose start position the harness also
uses ("shared") and, of those, the share with the same τ ("equal").

    python scripts/dflash_port/ttscmp/live/calib.py --run-dir output/dflash-lora/ttscmp/live/runs_n8 \
        --harness output/dflash-lora/ttscmp/eval/calib --arm baseline --variant tts-frozen-exact
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_harness(harness, arm, variant):
    d = Path(harness) / f"live_{arm}" / f"P0_{variant}"
    rows = []
    for f in sorted(d.glob("shard*.json")) + sorted(d.glob(".partial_shard*.json")):
        data = json.loads(f.read_text())
        rows += data if isinstance(data, list) else data["rows"]
    return {r["id"]: r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--json", help="write the table here")
    args = ap.parse_args()
    rows = load_harness(args.harness, args.arm, args.variant)
    per = defaultdict(lambda: {"rows": 0, "live_tok": 0, "live_rounds": 0, "h_tok": 0, "h_rounds": 0,
                               "prefix_rounds": 0, "live_rounds_total": 0, "identical_rows": 0,
                               "shared": 0, "equal": 0})
    detail = []
    for rid, r in sorted(rows.items()):
        f = Path(args.run_dir) / "accept" / args.arm / f"{rid}.txt"
        if not f.exists():
            continue
        live = [int(x) + 1 for x in f.read_text().split()]
        h = r["walk_taus"]
        k = 0
        while k < min(len(live), len(h)) and live[k] == h[k]:
            k += 1
        ph, cum = {}, 0
        for t in h:
            ph[cum] = t
            cum += t
        cum, live_at = 0, {}
        for t in live:
            live_at[cum] = t
            cum += t
        shared = [q for q in live_at if q in ph]
        equal = sum(live_at[q] == ph[q] for q in shared)
        bench = r["category"]
        for key in (bench, "all"):
            p = per[key]
            p["rows"] += 1
            p["live_tok"] += sum(live)
            p["live_rounds"] += len(live)
            p["h_tok"] += sum(h)
            p["h_rounds"] += len(h)
            p["prefix_rounds"] += k
            p["live_rounds_total"] += len(live)
            p["identical_rows"] += int(live == h)
            p["shared"] += len(shared)
            p["equal"] += equal
        detail.append({"id": rid, "benchmark": bench, "live_al": sum(live) / len(live), "harness_al": sum(h) / len(h),
                       "live_rounds": len(live), "harness_rounds": len(h), "first_diff_round": k,
                       "shared_pct": 100 * len(shared) / len(live), "equal_of_shared_pct": 100 * equal / max(1, len(shared))})
    table = {}
    print(f"{args.arm} / {args.variant}")
    print(f"{'benchmark':<24}{'rows':>5}{'live AL':>9}{'harn AL':>9}{'Δ%':>7}{'prefix%':>9}{'shared%':>9}{'equal%':>8}{'identical':>10}")
    for key, p in sorted(per.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        la, ha = p["live_tok"] / p["live_rounds"], p["h_tok"] / p["h_rounds"]
        table[key] = {"rows": p["rows"], "live_al": la, "harness_al": ha, "delta_pct": 100 * (ha - la) / la,
                      "prefix_equal_pct": 100 * p["prefix_rounds"] / p["live_rounds_total"],
                      "identical_rows": p["identical_rows"], "shared_pct": 100 * p["shared"] / p["live_rounds_total"],
                      "equal_of_shared_pct": 100 * p["equal"] / max(1, p["shared"])}
        t = table[key]
        print(f"{key:<24}{p['rows']:>5}{la:>9.3f}{ha:>9.3f}{t['delta_pct']:>7.2f}{t['prefix_equal_pct']:>9.1f}{t['shared_pct']:>9.1f}{t['equal_of_shared_pct']:>8.1f}"
              f"{p['identical_rows']:>10}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"table": table, "rows": detail}, indent=1))


if __name__ == "__main__":
    main()
