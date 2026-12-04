#!/usr/bin/env bash
# LHTRAIN Track A smoke (2026-12-04): A1-A5 for 40 updates each, all at once on GPUs 2-6, sharing ONE extractor
# (extractor.sh on GPU 7). Measures s/update, data wait and peak memory at 40,960-token microbatches. No hub, no W&B.
#   setsid nohup scripts/dflash_port/lhtrain/smoke.sh > output/dflash-lora/lhtrain/logs/smoke.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
logs=output/dflash-lora/lhtrain/logs/smoke
mkdir -p "$logs"
gpu=2
for arm in a1_amb_window a2_static a3_amb_last a4_big_window a5_big_last; do
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/run_arm.py "examples/dflash-lora/lhtrain/smoke_$arm.yaml" \
    --tier think100k-smoke --mode train --output-root /workspace/yusuf/runs/dflash --no-wandb --no-hub \
    --machine examples/dflash-lora/machine.local.yaml > "$logs/$arm.log" 2>&1 &
  echo "[$(date -u +%T)] $arm on GPU $gpu pid $!"
  gpu=$((gpu + 1))
done
wait
echo "[$(date -u +%T)] SMOKE DONE"
