#!/usr/bin/env bash
# LHTRAIN Track A training (2026-12-04): A1-A5, 1 epoch (5,556 updates), all at once on GPUs 2-6, sharing ONE
# extractor (extractor.sh on GPU 7, D4). W&B on (WANDB_API_KEY from the environment only); no HF push from the
# trainer (snapshots are published privately afterwards). Resumable: rerunning resumes each arm from its checkpoint.
#   WANDB_API_KEY=... setsid nohup scripts/dflash_port/lhtrain/train.sh > output/dflash-lora/lhtrain/logs/train.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
logs=output/dflash-lora/lhtrain/logs/train
mkdir -p "$logs"
: "${WANDB_API_KEY:?W&B key in the environment}"
gpu=2
for arm in a1_amb_window a2_static a3_amb_last a4_big_window a5_big_last; do
  (
    for attempt in 1 2 3; do
      CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/run_arm.py "examples/dflash-lora/lhtrain/$arm.yaml" \
        --tier think100k --mode train --output-root /workspace/yusuf/runs/dflash --no-hub \
        --machine examples/dflash-lora/machine.local.yaml >> "$logs/$arm.log" 2>&1 && { echo "[$(date -u +%T)] $arm DONE"; exit 0; }
      echo "[$(date -u +%T)] $arm attempt $attempt FAILED"
      sleep 60
    done
    exit 1
  ) &
  echo "[$(date -u +%T)] $arm on GPU $gpu"
  gpu=$((gpu + 1))
done
wait
echo "[$(date -u +%T)] TRAIN LANES DONE"
