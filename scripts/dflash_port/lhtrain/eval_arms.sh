#!/usr/bin/env bash
# LHTRAIN Track A: evaluate each arm as soon as its training is DONE, on the GPUs it frees (2026-12-04).
#   A1 -> GPU 2, A2 -> GPU 3, A3 -> GPU 4 (trainer GPUs; shared extractor on GPU 7 stopped once A1-A3 are all done,
#   then GPU 7 runs the FEAT24K reading controls); A4 -> GPUs 6 + 5, A5 -> GPUs 1 + 0 (trainer + its own extractor,
#   which big_arm.sh stops after training).
# Per generator arm: recompute mode, P in {0, 256, 512, 1024, 2048}, test then OOD v4; then stale mode at P = 1024.
# Static A2: P = 0 only. Output: output/dflash-lora/lhtrain/eval/<arm>/ (refresh_eval.py; merged per arm).
#   setsid nohup scripts/dflash_port/lhtrain/eval_arms.sh > output/dflash-lora/lhtrain/logs/eval_arms.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/lhtrain/eval
LOGS=output/dflash-lora/lhtrain/logs
mkdir -p "$OUT" "$LOGS/eval"
RUNS=/workspace/yusuf/runs/dflash/think100k
PERIODS=0,256,512,1024,2048
say() { echo "[$(date -u +%T)] $*"; }
wait_for() { until grep -q "$2" "$1" 2>/dev/null; do sleep 120; done; }
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
evaluate() {  # gpu arm run split periods mode
  local gpu=$1 arm=$2 run=$3 split=$4 periods=$5 mode=$6
  say "$arm $split P=$periods $mode on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$run" \
    --split "$split" --periods "$periods" --mode "$mode" --out "$OUT/$arm" >> "$LOGS/eval/$arm.log" 2>&1 \
    || say "$arm $split $mode FAILED"
}
arm_eval() {  # arm run marker_file marker periods gpu_a [gpu_b]
  local arm=$1 run=$2 file=$3 marker=$4 periods=$5 ga=$6 gb=${7:-}
  wait_for "$file" "$marker"
  say "$arm trained"
  if [ -n "$gb" ]; then
    until gpu_free "$gb"; do sleep 30; done  # its extractor has stopped
    evaluate "$ga" "$arm" "$run" test "$periods" recompute &
    evaluate "$gb" "$arm" "$run" ood "$periods" recompute &
    wait
  else
    evaluate "$ga" "$arm" "$run" test "$periods" recompute
    evaluate "$ga" "$arm" "$run" ood "$periods" recompute
  fi
  if [ "$periods" != 0 ]; then
    evaluate "$ga" "$arm" "$run" test 1024 stale
    evaluate "${gb:-$ga}" "$arm" "$run" ood 1024 stale
  fi
  .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py merge --out "$OUT/$arm" >> "$LOGS/eval/$arm.log" 2>&1
  say "$arm EVAL DONE"
}
name() { echo "$RUNS/lhtrain-think100k-$1-1ep-kl"; }
arm_eval a1_amb_window "$(name amb-attn-r64-wmean)" "$LOGS/train.log" "a1_amb_window DONE" $PERIODS 2 &
arm_eval a2_static "$(name static-lora-attn-r64)" "$LOGS/train.log" "a2_static DONE" 0 3 &
arm_eval a3_amb_last "$(name amb-attn-r64-last)" "$LOGS/train.log" "a3_amb_last DONE" $PERIODS 4 &
arm_eval a4_big_window "$(name generator-attn-r64-pt256-wmean)" "$LOGS/big_a4.log" "a4_big_window: DONE" $PERIODS 6 5 &
arm_eval a5_big_last "$(name generator-attn-r64-pt256-last)" "$LOGS/big_a5.log" "a5_big_last: DONE" $PERIODS 1 0 &
(
  # A1-A3 all trained: stop the shared extractor (GPU 7), then the FEAT24K reading controls there.
  wait_for "$LOGS/train.log" "TRAIN LANES DONE"
  # launch_vllm execs `vllm ... serve`, which leads its own process group (engine core included): stop the group.
  for pid in $(pgrep -f "vllm.entrypoints.cli.main serve .*--port 8000( |$)"); do kill -- -"$pid" 2>/dev/null; done
  until gpu_free 7; do sleep 30; done
  say "shared extractor stopped; FEAT24K controls on GPU 7"
  mkdir -p output/dflash-lora/feat24k/controls
  for tag in tmean ub150; do
    CUDA_VISIBLE_DEVICES=7 .venv/bin/python scripts/dflash_port/gendiag/controls.py \
      "examples/dflash-lora/feat24k/generator_r64_24k_$tag.yaml" --tier newmix24k \
      --out "output/dflash-lora/feat24k/controls/controls_$tag.json" --split val --per-category 100 \
      > "$LOGS/eval/controls_$tag.log" 2>&1 || say "controls $tag FAILED"
    say "controls $tag done"
  done
) &
wait
say "ALL ARM EVALS DONE"
