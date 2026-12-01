#!/usr/bin/env bash
# AMB rank sweep: per-rank post-training analysis on the rank's own GPU, after its lane is done
# (train -> eval -> test -> OOD), so host RAM is never shared with that rank's training process.
#   setsid nohup scripts/dflash_port/amb_rank/analysis_queue.sh [RANK ...] > $RUNS/analysis/queue.log 2>&1 &
# 1. reading controls (gendiag/controls.py, 600 validation rows, full variant set);
# 2. "Where the learning went" (backbones/posthoc_dynamics.py: rho, PR, wrong-input, Shapley tau split, update ratios).
# Skips outputs that exist. Host peak measured on the smoke: r1024 controls ~170 GiB.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
RUNS=/workspace/yusuf/runs/amb_rank
OUT=output/dflash-lora/amb_rank
mkdir -p "$OUT/controls" "$OUT/posthoc" "$RUNS/analysis"
declare -A GPU=([4]=0 [8]=1 [16]=2 [32]=3 [128]=4 [256]=5 [512]=6 [1024]=7)
ranks=("$@")
[ ${#ranks[@]} -eq 0 ] && ranks=(4 8 16 32 128 256 512 1024)
one() {
  local r=$1 gpu=${GPU[$1]} recipe=examples/dflash-lora/amb_rank/amb_r$1_100k.yaml
  until grep -q "all matrices done" "$RUNS/lanes/lane_r$r.log" 2>/dev/null; do sleep 300; done
  if [ ! -s "$OUT/controls/controls_r$r.json" ]; then
    echo "[$(date -u +%T)] r$r controls (gpu $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/gendiag/controls.py "$recipe" --tier newmix100k \
      --out "$OUT/controls/controls_r$r.json" --split val --per-category 100 > "$RUNS/analysis/controls_r$r.log" 2>&1
    echo "[$(date -u +%T)] r$r controls exit=$?"
  fi
  if [ ! -s "$OUT/posthoc/posthoc_r$r.json" ]; then
    echo "[$(date -u +%T)] r$r posthoc (gpu $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/backbones/posthoc_dynamics.py "$recipe" --tier newmix100k \
      --out "$OUT/posthoc/posthoc_r$r.json" > "$RUNS/analysis/posthoc_r$r.log" 2>&1
    echo "[$(date -u +%T)] r$r posthoc exit=$?"
  fi
}
ref64() {  # AMB r64 reference (NEWMIX 102K): posthoc only (its controls exist: output/dflash-lora/amb/controls/controls_100k.json)
  until grep -q "r4 posthoc exit" "$RUNS/analysis/queue.log" 2>/dev/null; do sleep 300; done
  [ -s "$OUT/posthoc/posthoc_r64.json" ] && return
  echo "[$(date -u +%T)] r64 reference posthoc (gpu 0)"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/dflash_port/backbones/posthoc_dynamics.py examples/dflash-lora/newmix/amb_r64_100k.yaml \
    --tier newmix100k --out "$OUT/posthoc/posthoc_r64.json" > "$RUNS/analysis/posthoc_r64.log" 2>&1
  echo "[$(date -u +%T)] r64 posthoc exit=$?"
}
for r in "${ranks[@]}"; do one "$r" & done
ref64 &
wait
echo "[$(date -u +%T)] ANALYSIS QUEUE DONE"
