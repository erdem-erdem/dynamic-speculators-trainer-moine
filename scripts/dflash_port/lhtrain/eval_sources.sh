#!/usr/bin/env bash
# LHTRAIN Track A source controls (2026-12-05): is the refresh gain row-specific? A4's τ barely depends on P (256 ≈ 2048)
# but P > 0 is +0.67 over P = 0. Per big-generator arm (A4 on GPU 2, A5 on GPU 3; co-located with the A1/A2 trainers,
# which wait on the shared extractor):
#   once  P = 256, 1024: a single refresh at c = P, held to the end;
#   xrow  P = 0, 256:    every adapter from the previous row's conditions (same category).
# Test then OOD v4, recompute. Output next to the arm's main eval: output/dflash-lora/lhtrain/eval/<arm>/<split>/P*_recompute-<source>/.
#   setsid nohup scripts/dflash_port/lhtrain/eval_sources.sh > output/dflash-lora/lhtrain/logs/eval_sources.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/lhtrain/eval
LOGS=output/dflash-lora/lhtrain/logs/eval
RUNS=/workspace/yusuf/runs/dflash/think100k
one() {  # gpu arm run
  local gpu=$1 arm=$2 run=$3
  for split in test ood; do
    for spec in once:256,1024 xrow:0,256; do
      echo "[$(date -u +%T)] $arm $split ${spec%%:*} P=${spec#*:} on GPU $gpu"
      CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$run" \
        --split "$split" --periods "${spec#*:}" --source "${spec%%:*}" --out "$OUT/$arm" >> "$LOGS/${arm}_sources.log" 2>&1 \
        || echo "[$(date -u +%T)] $arm $split ${spec%%:*} FAILED"
    done
  done
  echo "[$(date -u +%T)] $arm SOURCES DONE"
}
one 2 a4_big_window "$RUNS/lhtrain-think100k-generator-attn-r64-pt256-wmean-1ep-kl" &
one 3 a5_big_last "$RUNS/lhtrain-think100k-generator-attn-r64-pt256-last-1ep-kl" &
wait
echo "[$(date -u +%T)] SOURCES DONE"
