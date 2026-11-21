#!/usr/bin/env bash
# AMB reading controls (GENDIAG controls.py, 600 validation rows, full variant set) on GPU 1:
# 24K AMB after the full-FT 24K lane frees GPU 1 memory; 102K AMB after its own lane. 2026-11-21.
#   nohup scripts/dflash_port/amb/queue_controls.sh > /workspace/yusuf/runs/amb/controls.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/amb/controls
mkdir -p "$OUT"
wait_for() { until grep -q "all matrices done" "$1" 2>/dev/null; do sleep 120; done; }
wait_for /workspace/yusuf/runs/amb/lanes/lane0.log      # AMB 24K trained + evaluated
wait_for /workspace/yusuf/runs/fullft/lanes/lane1.log   # full FT 24K done: GPU 1 has room
echo "[$(date -u +%H:%M:%S)] controls 24K AMB"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/dflash_port/gendiag/controls.py examples/dflash-lora/newmix/amb_r64_24k.yaml \
  --tier newmix24k --out "$OUT/controls_24k.json" --split val --per-category 100 > /workspace/yusuf/runs/amb/controls_24k.log 2>&1
echo "[$(date -u +%H:%M:%S)] 24K exit=$?"
wait_for /workspace/yusuf/runs/amb/lanes/lane1.log      # AMB 102K trained + evaluated
echo "[$(date -u +%H:%M:%S)] controls 102K AMB"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/dflash_port/gendiag/controls.py examples/dflash-lora/newmix/amb_r64_100k.yaml \
  --tier newmix100k --out "$OUT/controls_100k.json" --split val --per-category 100 > /workspace/yusuf/runs/amb/controls_100k.log 2>&1
echo "[$(date -u +%H:%M:%S)] 102K exit=$?"
echo "[$(date -u +%H:%M:%S)] CONTROLS DONE"
