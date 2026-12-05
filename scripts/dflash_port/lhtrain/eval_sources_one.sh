#!/usr/bin/env bash
# One arm × split of the source controls (see eval_sources.sh): GPU ARM RUN SPLIT [SPECS, default "once:256,1024 xrow:0,256"].
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
gpu=$1 arm=$2 run=$3 split=$4 specs=${5:-once:256,1024 xrow:0,256}
for spec in $specs; do
  echo "[$(date -u +%T)] $arm $split ${spec%%:*} P=${spec#*:} on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$run" --split "$split" \
    --periods "${spec#*:}" --source "${spec%%:*}" --out "output/dflash-lora/lhtrain/eval/$arm" \
    >> "output/dflash-lora/lhtrain/logs/eval/${arm}_sources.log" 2>&1 || echo "[$(date -u +%T)] $arm $split ${spec%%:*} FAILED"
done
echo "[$(date -u +%T)] $arm $split SOURCES DONE"
