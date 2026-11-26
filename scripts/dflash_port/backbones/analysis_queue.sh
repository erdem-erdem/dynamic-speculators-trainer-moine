#!/usr/bin/env bash
# BACKBONES §7.2-§7.6 analyses on trained runs: reading controls, dynamism, mechanism probes.
#
#   nohup scripts/dflash_port/backbones/analysis_queue.sh GPU ARM [ARM ...] > /workspace/yusuf/runs/backbones/analysis_GPU.log 2>&1 &
#
# ARM = a recipe path (*.yaml, e.g. the reference arms examples/dflash-lora/newmix/amb_r64_24k.yaml) or a recipe suffix in examples/dflash-lora/backbones/ (mlp attn_self attn_cross attn_crossonly denoise conv1d
# conv2d hyperconv contr0p1 contr0p05), or "all" for the 10. TIER (default newmix24k) and OUT
# (default output/dflash-lora/backbones) can be overridden, e.g. TIER=smoke-backbones with the smoke_* arms.
# Per arm, after its training run is complete (waits for run_record_train.json with status completed):
#   controls.py (600 validation rows, all variants; zbar/dbar skipped for token backbones) -> controls/controls_<arm>.json
#   dynamism.py (600 rows)                                                                   -> dynamism/dynamism_<arm>.json
#   knockouts.py (600 rows, per module type: mean / static replacement) -> knockouts/knockouts_<arm>.json
#   probes.py <probe> for the arm's mechanism                                                -> probes/<probe>_<arm>.json
# Existing outputs are skipped, so a rerun resumes. Waits for a free GPU (no compute process, < WAIT_MIB MiB), unless
# SHARE=1: then it runs next to a training on the same GPU, capped at GENDIAG_MEM_FRACTION (default 0.45) of its memory
# so that this process, never the training, fails if memory runs short.
set -uo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
gpu="${1:?usage: analysis_queue.sh GPU ARM [ARM ...]}"; shift
TIER="${TIER:-newmix24k}"
OUT="${OUT:-output/dflash-lora/backbones}"
WAIT_MIB="${WAIT_MIB:-1000}"
PER_CATEGORY="${PER_CATEGORY:-100}"
RUNS=/workspace/yusuf/runs/dflash
arms=("$@")
[ "${arms[0]:-}" = all ] && arms=(mlp attn_self contr0p1 contr0p05 attn_cross attn_crossonly conv1d conv2d denoise hyperconv)
probe_of() {
  case "$1" in
    *attn_self|*attn_cross|*attn_crossonly) echo attention ;;
    *denoise) echo denoise ;;
    *conv1d|*conv2d) echo film ;;
    *hyperconv) echo hyperconv ;;
    *mlp) echo mlp ;;
    *) echo "" ;;
  esac
}
recipe_of() { case "$1" in *.yaml) echo "$1" ;; *) echo "examples/dflash-lora/backbones/$1.yaml" ;; esac; }
key_of() { case "$1" in *.yaml) basename "$1" .yaml ;; *) echo "$1" ;; esac; }
run_name() { sed -n 's/^name: //p' "$(recipe_of "$1")"; }
gpu_free() {
  [ "${SHARE:-0}" = 1 ] && return 0
  local used procs
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  [ "$procs" -eq 0 ] && [ "$used" -lt "$WAIT_MIB" ]
}
step() {  # step OUTFILE CMD...
  local out=$1; shift
  if [ -s "$out" ]; then echo "[$(date -u +%T)] skip (exists) $out"; return 0; fi
  until gpu_free; do echo "[$(date -u +%T)] waiting for GPU $gpu"; sleep 300; done
  echo "[$(date -u +%T)] gpu=$gpu: $*"
  GENDIAG_MEM_FRACTION="${GENDIAG_MEM_FRACTION:-$([ "${SHARE:-0}" = 1 ] && echo 0.45)}" \
    CUDA_VISIBLE_DEVICES="$gpu" "$@" || echo "[$(date -u +%T)] FAILED: $*"
}
for item in "${arms[@]}"; do
  recipe=$(recipe_of "$item")
  arm=$(key_of "$item")
  record="$RUNS/$TIER/$(run_name "$item")/run_record_train.json"
  until [ -f "$record" ] && grep -q '"status": "completed"' "$record"; do
    echo "[$(date -u +%T)] $arm: waiting for completed training ($record)"; sleep 600
  done
  step "$OUT/controls/controls_$arm.json" .venv/bin/python scripts/dflash_port/gendiag/controls.py "$recipe" \
    --tier "$TIER" --split val --per-category "$PER_CATEGORY" --out "$OUT/controls/controls_$arm.json"
  step "$OUT/dynamism/dynamism_$arm.json" .venv/bin/python scripts/dflash_port/backbones/dynamism.py "$recipe" \
    --tier "$TIER" --out "$OUT/dynamism/dynamism_$arm.json"
  step "$OUT/knockouts/knockouts_$arm.json" .venv/bin/python scripts/dflash_port/backbones/knockouts.py "$recipe" \
    --tier "$TIER" --out "$OUT/knockouts/knockouts_$arm.json"
  probe=$(probe_of "$arm")
  if [ -n "$probe" ]; then
    per=$PER_CATEGORY; [ "$probe" = hyperconv ] && per=17  # channel zeroing on ~100 rows (PLAN §7.6)
    step "$OUT/probes/${probe}_$arm.json" .venv/bin/python scripts/dflash_port/backbones/probes.py "$recipe" \
      --tier "$TIER" "$probe" --per-category "$per" --out "$OUT/probes/${probe}_$arm.json"
  fi
done
echo "[$(date -u +%T)] analysis queue done: ${arms[*]}"
