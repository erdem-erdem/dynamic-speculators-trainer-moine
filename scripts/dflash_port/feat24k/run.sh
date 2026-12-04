#!/usr/bin/env bash
# LHTRAIN Track B (user 2026-12-04): B1 (target mean pool) on GPU 0, B2 (UltraBERT-150M) on GPU 1. Each lane waits for
# its features file, then runs its matrix (train -> eval -> test -> OOD v4) with run_lane.sh; runs are published to HF
# privately in the background. Resumable: rerun to continue (completed entries are skipped).
#   setsid nohup scripts/dflash_port/feat24k/run.sh > output/dflash-lora/feat24k/logs/run.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
logs=output/dflash-lora/feat24k/logs
lane() {
  local gpu=$1 tag=$2 file=$3
  until [ -f "output/dflash-lora/feat24k/features/$file" ]; do sleep 30; done
  echo "[$(date -u +%T)] $tag: features ready, lane gpu=$gpu"
  VISIBILITY=private scripts/dflash_port/run_lane.sh "$gpu" "$logs" "examples/dflash-lora/matrices/feat24k_$tag.yaml" \
    > "$logs/lane_$tag.log" 2>&1
  echo "[$(date -u +%T)] $tag: lane exit=$?"
}
lane 0 tmean tmean.safetensors &
lane 1 ub150 ultrabert150m.safetensors &
wait
echo "[$(date -u +%T)] FEAT24K LANES DONE"
