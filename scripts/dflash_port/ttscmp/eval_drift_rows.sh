#!/usr/bin/env bash
# TTSCMP P1 (2026-12-05): every reference and LHTRAIN model on the drift page's NEWMIX rows (refresh_eval.py splits
# lhnewmix = NEWMIX test + validation thinking answers, 1,200; lhood = OOD v4 answers of the long-horizon study, 1,010).
# Recompute mode; generators at P 0 and 256. 16 jobs on 8 GPUs (job i on GPU i % 8, two in sequence per GPU).
# Output: output/dflash-lora/ttscmp/eval/<model>/<split>/P<P>_recompute/.
#   setsid nohup scripts/dflash_port/ttscmp/eval_drift_rows.sh > output/dflash-lora/ttscmp/logs/eval_drift_rows.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/ttscmp/eval
LOGS=output/dflash-lora/ttscmp/logs
NM=/workspace/yusuf/runs/dflash/newmix100k
TH=/workspace/yusuf/runs/dflash/think100k
MODELS=(
  "base base 0"
  "static102k $NM/newmix100k-static-lora-attn-r64-3ep-kl 0"
  "amb102k $NM/newmix100k-amb-attn-r64-3ep-kl-pt256 0,256"
  "a2_static $TH/lhtrain-think100k-static-lora-attn-r64-1ep-kl 0"
  "a1_amb_window $TH/lhtrain-think100k-amb-attn-r64-wmean-1ep-kl 0,256"
  "a3_amb_last $TH/lhtrain-think100k-amb-attn-r64-last-1ep-kl 0,256"
  "a4_big_window $TH/lhtrain-think100k-generator-attn-r64-pt256-wmean-1ep-kl 0,256"
  "a5_big_last $TH/lhtrain-think100k-generator-attn-r64-pt256-last-1ep-kl 0,256"
)
JOBS=()
for split in lhnewmix lhood; do for m in "${MODELS[@]}"; do JOBS+=("$split $m"); done; done
worker() {
  local g=$1
  for ((i = g; i < ${#JOBS[@]}; i += 8)); do
    read -r split name run periods <<< "${JOBS[$i]}"
    echo "[$(date -u +%T)] GPU $g: $name $split P=$periods"
    CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$run" --split "$split" \
      --periods "$periods" --out "$OUT/$name" >> "$LOGS/eval_${name}.log" 2>&1 || echo "[$(date -u +%T)] $name $split FAILED"
  done
}
for g in 0 1 2 3 4 5 6 7; do worker $g & done
wait
for m in "${MODELS[@]}"; do read -r name _ <<< "$m"
  .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py merge --out "$OUT/$name" >> "$LOGS/eval_${name}.log" 2>&1; done
echo "[$(date -u +%T)] DRIFT ROWS DONE"
