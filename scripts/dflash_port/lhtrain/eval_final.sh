#!/usr/bin/env bash
# LHTRAIN Track A: evaluations of A1-A3 (2026-12-05). Replaces eval_arms.sh's remaining part (A4/A5 were done by it):
# GPUs 0, 1, 5, 6 are free by now, so test and OOD v4 run in parallel instead of one after the other, and the FEAT24K
# controls (already done on GPUs 5/6) are not repeated.
#   A2 static:      P = 0;                 test on GPU 3, OOD on GPU 5.
#   A1 AMB window:  P 0..2048, stale 1024, then the source controls (once 256/1024, xrow 0/256); test GPU 2, OOD GPU 6.
#   A3 AMB last:    as A1;                                                                       test GPU 4, OOD GPU 0.
# After "TRAIN LANES DONE" the shared extractor (port 8000, GPU 7) is stopped.
#   setsid nohup scripts/dflash_port/lhtrain/eval_final.sh > output/dflash-lora/lhtrain/logs/eval_final.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/lhtrain/eval
LOGS=output/dflash-lora/lhtrain/logs
RUNS=/workspace/yusuf/runs/dflash/think100k
say() { echo "[$(date -u +%T)] $*"; }
wait_for() { until grep -q "$2" "$1" 2>/dev/null; do sleep 60; done; }
ev() {  # gpu arm run split periods mode source
  say "$2 $4 P=$5 $6 $7 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$3" --split "$4" \
    --periods "$5" --mode "$6" --source "$7" --out "$OUT/$2" >> "$LOGS/eval/$2.log" 2>&1 || say "$2 $4 $5 $6 $7 FAILED"
}
split_chain() {  # gpu arm run split generator?
  local gpu=$1 arm=$2 run=$3 split=$4 gen=$5
  if [ "$gen" = 1 ]; then
    ev "$gpu" "$arm" "$run" "$split" 0,256,512,1024,2048 recompute own
    ev "$gpu" "$arm" "$run" "$split" 1024 stale own
    ev "$gpu" "$arm" "$run" "$split" 256,1024 recompute once
    ev "$gpu" "$arm" "$run" "$split" 0,256 recompute xrow
  else
    ev "$gpu" "$arm" "$run" "$split" 0 recompute own
  fi
}
arm() {  # arm run gen gpu_test gpu_ood
  wait_for "$LOGS/train.log" "$1 DONE"
  say "$1 trained"
  split_chain "$4" "$1" "$2" test "$3" &
  split_chain "$5" "$1" "$2" ood "$3" &
  wait
  .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py merge --out "$OUT/$1" >> "$LOGS/eval/$1.log" 2>&1
  say "$1 EVAL DONE"
}
name() { echo "$RUNS/lhtrain-think100k-$1-1ep-kl"; }
arm a2_static "$(name static-lora-attn-r64)" 0 3 5 &
arm a1_amb_window "$(name amb-attn-r64-wmean)" 1 2 6 &
arm a3_amb_last "$(name amb-attn-r64-last)" 1 4 0 &
(
  wait_for "$LOGS/train.log" "TRAIN LANES DONE"
  for pid in $(pgrep -f "vllm.entrypoints.cli.main serve .*--port 8000( |$)"); do kill -- -"$pid" 2>/dev/null; done
  say "shared extractor stopped"
) &
wait
say "ALL FINAL EVALS DONE"
