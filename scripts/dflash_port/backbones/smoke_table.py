"""Smoke table (PLAN §6 step 7) from /workspace/yusuf/runs/backbones/smoke/metrics_<arm>.jsonl and each run's metrics.json.

    python scripts/dflash_port/backbones/smoke_table.py
"""

import json
import re
from pathlib import Path

SMOKE = Path("/workspace/yusuf/runs/backbones/smoke")
RUNS = Path("/workspace/yusuf/runs/dflash/smoke-backbones")
ARMS = ["mlp", "attn_self", "attn_cross", "attn_crossonly", "denoise", "conv1d", "conv2d", "hyperconv", "contr0p1"]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    print("| arm | params total / backbone module / reader (M) | loss first 5 → last 5 | finite | clipped share | "
          "grad norm median | s/update (steady) | gen fwd+bwd ms | peak GPU GiB | val τ u0 → u40 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        smoke, runs = SMOKE, RUNS
        if not (smoke / f"metrics_{arm}.jsonl").exists():  # round 1 archive (contrastive: legacy path unchanged)
            smoke, runs = SMOKE / "v1", RUNS.with_name(RUNS.name + "-v1")
        path = smoke / f"metrics_{arm}.jsonl"
        if not path.exists():
            print(f"| {arm} | pending |")
            continue
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        loss = [r["train/drafter_loss"] for r in rows]
        grads = sorted(r["train/grad_norm"] for r in rows)
        steady = rows[5:] or rows
        sec = mean([r.get("train/gpu_compute_seconds", 0) + r.get("train/data_wait_seconds", 0) for r in steady])
        gen = mean([r.get("train/generator_forward_seconds", 0) + r.get("train/generator_backward_seconds", 0) for r in steady]) * 1000
        peak = max(r.get("train/gpu_peak_allocated_bytes", 0) for r in rows) / 2**30
        log = (smoke / f"train_{arm}.log").read_text() if (smoke / f"train_{arm}.log").exists() else ""
        m = re.search(r"parameters per part=(\{[^}]*\})", log)
        if m:
            c = eval(m.group(1))  # noqa: S307 -- our own log line
            params = f"{c['total'] / 1e6:.1f} / {c['backbone_module'] / 1e6:.1f} / {c.get('reader', 0) / 1e6:.1f}"
        else:
            m = re.search(r"Generator parameters=([\d,]+)", log)
            params = f"{int(m.group(1).replace(',', '')) / 1e6:.1f} (legacy)" if m else "?"
        name = f"smoke-bb-{arm.replace('_', '-')}"
        val = runs / name / "pretraining" / name / "metrics.json"
        tau = "?"
        if val.exists():
            hist = json.loads(val.read_text())
            tau = " → ".join(f"{h['contexts']['1']['eal']:.4f}" for h in hist)
        finite = all(x == x and abs(x) < float("inf") for x in loss)
        print(f"| {arm} | {params} | {mean(loss[:5]):.4f} → {mean(loss[-5:]):.4f} ({len(loss)} upd) | {finite} | "
              f"{mean([r['train/gradient_clipped'] for r in rows]):.2f} | {grads[len(grads) // 2]:.3f} | {sec:.2f} | "
              f"{gen:.0f} | {peak:.1f} | {tau} |")
        if "contr" in arm:
            keys = ["train/contrastive_loss", "train/contrastive_gap", "train/contrastive_gap_same",
                    "train/contrastive_gap_cross", "train/contrastive_active_frac", "train/contrastive_same_share"]
            print("|  | " + "; ".join(f"{k.split('/')[1]} {mean([r[k] for r in rows if k in r]):.4g}" for k in keys) + " |")


if __name__ == "__main__":
    main()
