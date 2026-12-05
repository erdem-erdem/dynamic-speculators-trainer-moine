#!/usr/bin/env bash
# TTSCMP P5 (V6 / V7), 2026-12-05: the harness on the live answers, against the live accept logs (live/calib.py).
# Waits for "LIVE DONE" in logs/live_n8.log, then on two GPUs:
#   GPU A: V6  baseline answers, frozen walk (--no-update), exact verify   -> then V7b: TTS answers, ref targets
#   GPU B: V7  TTS answers, TTS updates (the authors' foreach Adam), exact verify
# Benchmarks: BENCH (default AIME24/25 + math500_hard: the longest and a short set). Stops taking rows at STOP_AT.
#   GPU_A=0 GPU_B=1 STOP_AT=<unix> setsid nohup scripts/dflash_port/ttscmp/live/p5.sh > output/dflash-lora/ttscmp/logs/p5.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
GPU_A=${GPU_A:-0}
GPU_B=${GPU_B:-1}
STOP_AT=${STOP_AT:-0}
BENCH=${BENCH:-aime2024,aime2025,math500_hard}
RUN=output/dflash-lora/ttscmp/live/runs_n8
OUT=output/dflash-lora/ttscmp/eval/calib
H="scripts/dflash_port/ttscmp/tts_harness.py run --out $OUT --categories $BENCH --stop-at $STOP_AT"
until grep -q "LIVE DONE" output/dflash-lora/ttscmp/logs/live_n8.log; do sleep 60; done
echo "[$(date -u +%T)] live done; P5 start"
(
  CUDA_VISIBLE_DEVICES=$GPU_A .venv/bin/python $H --split "live:$RUN/qwen3-8b_dflash:baseline" --no-update --target-mode exact
  echo "[$(date -u +%T)] V6 exit $?"
  CUDA_VISIBLE_DEVICES=$GPU_A .venv/bin/python $H --split "live:$RUN/qwen3-8b_dflash:tts_s1" --target-mode ref
  echo "[$(date -u +%T)] V7b (ref) exit $?"
) &
(
  CUDA_VISIBLE_DEVICES=$GPU_B .venv/bin/python $H --split "live:$RUN/qwen3-8b_dflash:tts_s1" --target-mode exact
  echo "[$(date -u +%T)] V7 exit $?"
) &
wait
for spec in "baseline tts-frozen-exact" "tts_s1 tts-lk-lr1e-05-s1-exact" "tts_s1 tts-lk-lr1e-05-s1"; do
  set -- $spec
  .venv/bin/python scripts/dflash_port/ttscmp/live/calib.py --run-dir $RUN --harness $OUT --arm $1 --variant $2 \
    --json output/dflash-lora/ttscmp/analysis/calib_$1_$2.json
done
echo "P5 DONE $(date -u +%T)"
