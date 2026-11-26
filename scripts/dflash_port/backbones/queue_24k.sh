#!/usr/bin/env bash
# BACKBONES: queue the 10 NEWMIX 24K runs on two GPU lanes (dflash_port/backbones/PLAN.md §8).
#
#   nohup scripts/dflash_port/backbones/queue_24k.sh > /workspace/yusuf/runs/backbones/queue.log 2>&1 &
#
# Order (PLAN §8): runs 1, 2, 9, 10 first (M, A1, contrastive pair), then 3, 4, 6, 7, then 5, 8.
#   lane GPU 0: M -> CT 0.1  -> A2 -> C1 -> D3
#   lane GPU 1: A1 -> CT 0.05 -> A3 -> C2 -> C3
# Each matrix = train + eval + test + OOD v4 (run_lane.sh: W&B on, one retry, resumes completed entries).
# Before each matrix the lane waits until its GPU has no compute process and < WAIT_MIB MiB used, so it never
# competes with other jobs (e.g. the user's vLLM workers). Trained runs are pushed to HF as PRIVATE repos.
# Logs: /workspace/yusuf/runs/backbones/{queue,lane0,lane1}.log and push_<matrix>.log.
# Rerunning is safe: completed entries are skipped.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
LOGS="${LOGS:-/workspace/yusuf/runs/backbones}"
WAIT_MIB="${WAIT_MIB:-1000}"
mkdir -p "$LOGS"
M=examples/dflash-lora/matrices
LANE0=(mlp contr0p1 attn_cross conv1d denoise)
LANE1=(attn_self contr0p05 attn_crossonly conv2d hyperconv)

gpu_free() {
  local gpu=$1 used procs
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  [ "$procs" -eq 0 ] && [ "$used" -lt "$WAIT_MIB" ]
}

lane() {
  local gpu=$1; shift
  for arm in "$@"; do
    until gpu_free "$gpu"; do
      echo "[$(date -u +%F' '%T)] lane gpu=$gpu: waiting for a free GPU before $arm"
      sleep 300
    done
    echo "[$(date -u +%F' '%T)] lane gpu=$gpu: start $arm"
    VISIBILITY=private scripts/dflash_port/run_lane.sh "$gpu" "$LOGS" "$M/backbones24k_${arm}.yaml"
    echo "[$(date -u +%F' '%T)] lane gpu=$gpu: done $arm"
  done
}

echo "[$(date -u +%F' '%T)] queue start at $(git rev-parse --short HEAD); logs $LOGS"
lane 0 "${LANE0[@]}" > "$LOGS/lane0.log" 2>&1 &
pid0=$!
sleep 120  # stagger the two lanes' first data loads
lane 1 "${LANE1[@]}" > "$LOGS/lane1.log" 2>&1 &
pid1=$!
status=0
wait "$pid0" || status=1
wait "$pid1" || status=1
echo "[$(date -u +%F' '%T)] queue finished (status $status)"
exit "$status"
