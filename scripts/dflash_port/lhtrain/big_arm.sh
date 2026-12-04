#!/usr/bin/env bash
# LHTRAIN Track A (user 2026-12-04): one big-generator arm with ITS OWN extractor. A4/A5 were stopped on the shared
# extractor (5 trainers on 1 server were data-bound) and restart from zero, each with a dedicated server; A1-A3 keep the
# shared one. Data order, draws, seed and schedule come from the recipe, so only the timing changes.
#   ARM=a4_big_window SERVER_GPU=5 TRAIN_GPU=6 PORT=8001 WANDB_API_KEY=... scripts/dflash_port/lhtrain/big_arm.sh
# Optional WAIT_FOR_FILE: block until that file contains WAIT_FOR_TEXT, and until both GPUs are empty (used to start A5
# when the 24K lanes have finished with GPUs 0-1).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${ARM:?}" "${SERVER_GPU:?}" "${TRAIN_GPU:?}" "${PORT:?}" "${WANDB_API_KEY:?W&B key in the environment}"
logs=output/dflash-lora/lhtrain/logs
mkdir -p "$logs/train"
recipe="examples/dflash-lora/lhtrain/$ARM.yaml"
say() { echo "[$(date -u +%T)] $ARM: $*"; }
gpu_empty() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
if [ -n "${WAIT_FOR_FILE:-}" ]; then
  say "waiting for '${WAIT_FOR_TEXT}' in $WAIT_FOR_FILE and empty GPUs $SERVER_GPU,$TRAIN_GPU"
  until grep -q "$WAIT_FOR_TEXT" "$WAIT_FOR_FILE" 2>/dev/null && gpu_empty "$SERVER_GPU" && gpu_empty "$TRAIN_GPU"; do
    sleep 60
  done
fi
server_up() { curl -sf -m 5 "http://127.0.0.1:${PORT}/v1/models" > /dev/null; }
start_server() {
  say "starting extractor on GPU $SERVER_GPU port $PORT"
  GPU=$SERVER_GPU PORT=$PORT RECIPE=$recipe setsid scripts/dflash_port/lhtrain/extractor.sh \
    >> "$logs/extractor-$ARM.log" 2>&1 < /dev/null &
  server_pid=$!
  until server_up; do
    kill -0 "$server_pid" 2>/dev/null || { say "extractor exited"; return 1; }
    sleep 10
  done
  say "extractor ready"
}
for attempt in 1 2 3; do
  server_up || start_server || { sleep 60; continue; }
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU .venv/bin/python scripts/dflash_port/run_arm.py "$recipe" \
    --tier think100k --mode train --output-root /workspace/yusuf/runs/dflash --no-hub \
    --machine examples/dflash-lora/machine.local.yaml >> "$logs/train/$ARM.log" 2>&1 && { say "DONE"; break; }
  say "attempt $attempt FAILED"
  sleep 60
done
# The arm is finished (or gave up): free the server GPU.
if [ -n "${server_pid:-}" ]; then kill -- -"$server_pid" 2>/dev/null || kill "$server_pid" 2>/dev/null; fi
say "extractor stopped"
