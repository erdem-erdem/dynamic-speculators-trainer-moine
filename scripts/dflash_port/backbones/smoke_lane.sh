#!/usr/bin/env bash
# BACKBONES smoke lane (PLAN §6 step 7): 40-update trainings, no W&B, no hub.
#   scripts/dflash_port/backbones/smoke_lane.sh GPU ARM [ARM ...]   (ARM = smoke recipe suffix, e.g. attn_self)
set -uo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
gpu=$1; shift
logs=/workspace/yusuf/runs/backbones/smoke
mkdir -p "$logs"
for arm in "$@"; do
  echo "[$(date -u +%T)] gpu=$gpu start $arm"
  TRAIN_METRICS_JSONL="$logs/metrics_${arm}.jsonl" CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/dflash_port/run_arm.py \
    "examples/dflash-lora/backbones/smoke_${arm}.yaml" --tier smoke-backbones --mode train \
    --no-wandb --no-hub > "$logs/train_${arm}.log" 2>&1
  rc=$?; echo "[$(date -u +%T)] gpu=$gpu done $arm rc=$rc"
done
