"""TTSCMP P5 (V6 / V7): the harness walk on live answers against the live server's accept logs.

The harness (`tts_harness.py run --split live:<run_dir>:<arm> --target-mode exact`) walks each live answer and keeps
its per-round τ (`walk_taus`, tokens committed per round = accepted + 1). The live server logs one integer per verify
round: the number of accepted draft tokens (`<run_dir>/accept/<arm>/<rid>.txt`). Round i of one corresponds to round
i of the other as long as both accepted the same counts so far; after the first difference the rounds no longer line
up, so "rounds equal" is over the common prefix up to the first difference and AL is compared pooled.

    python scripts/dflash_port/ttscmp/live/calib.py --run-dir output/dflash-lora/ttscmp/live/runs_n8 \
        --harness output/dflash-lora/ttscmp/eval/calib --arm baseline --variant tts-frozen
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
                               "prefix_rounds": 0, "live_rounds_total": 0, "identical_rows": 0})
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
        detail.append({"id": rid, "benchmark": bench, "live_al": sum(live) / len(live), "harness_al": sum(h) / len(h),
                       "live_rounds": len(live), "harness_rounds": len(h), "first_diff_round": k})
    table = {}
    print(f"{args.arm} / {args.variant}")
    print(f"{'benchmark':<24}{'rows':>5}{'live AL':>9}{'harn AL':>9}{'Δ%':>7}{'prefix%':>9}{'identical':>10}")
    for key, p in sorted(per.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        la, ha = p["live_tok"] / p["live_rounds"], p["h_tok"] / p["h_rounds"]
        table[key] = {"rows": p["rows"], "live_al": la, "harness_al": ha, "delta_pct": 100 * (ha - la) / la,
                      "prefix_equal_pct": 100 * p["prefix_rounds"] / p["live_rounds_total"],
                      "identical_rows": p["identical_rows"]}
        t = table[key]
        print(f"{key:<24}{p['rows']:>5}{la:>9.3f}{ha:>9.3f}{t['delta_pct']:>7.2f}{t['prefix_equal_pct']:>9.1f}"
              f"{p['identical_rows']:>10}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"table": table, "rows": detail}, indent=1))


if __name__ == "__main__":
    main()
