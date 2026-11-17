#!/usr/bin/env bash
# GENDIAG: re-run the existing-checkpoint analyses that OOMed next to training.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="${1:-1}" GENDIAG_MEM_FRACTION="${GENDIAG_MEM_FRACTION:-0.38}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=/workspace/yusuf/runs/dflash/gendiag; E=examples/dflash-lora
run() { echo "[$(date -u +%H:%M:%S)] $*"; .venv/bin/python "$@" || echo "[$(date -u +%H:%M:%S)] FAILED: $*"; }
C=scripts/dflash_port/gendiag
[ -f $O/controls/abl24k-pt128-r128_val.json ] || run $C/controls.py $E/abl24k/generator_pt128_kl_r128.yaml --tier abl24k --per-subset 20 --out $O/controls/abl24k-pt128-r128_val.json
[ -f $O/controls/m0-4k_val.json ] || run $C/controls.py $E/m0/generator.yaml --tier tier1 --out $O/controls/m0-4k_val.json
[ -f $O/controls/abl24k-pm256_train.json ] || run $C/controls.py $E/abl24k/generator_pm256_kl_r32.yaml --tier abl24k --split train --per-category 50 --quick --out $O/controls/abl24k-pm256_train.json
[ -f $O/direction/abl24k-pm256_val.json ] || run $C/direction.py $E/abl24k/generator_pm256_kl_r32.yaml --tier abl24k --per-subset 20 --out $O/direction/abl24k-pm256_val.json
for spec in "mix100k-r64 mix100k $E/mix100k/generator_pt256_kl_r64.yaml" "abl24k-pt256-r64 abl24k $E/abl24k/generator_pt256_kl_r64.yaml" \
            "abl24k-pt128-r128 abl24k $E/abl24k/generator_pt128_kl_r128.yaml" "abl24k-pt32-r512 abl24k $E/abl24k/generator_pt32_kl_r512.yaml" \
            "abl24k-hybrid-r512 abl24k $E/abl24k/generator_hybrid32_kl_r512.yaml" "m0-4k tier1 $E/m0/generator.yaml"; do
  set -- $spec
  [ -f $O/internals/$1.json ] || run $C/internals.py $3 --tier $2 --per-category 32 --grad-rows 32 --out $O/internals/$1.json
done
[ -f $O/controls/mix24k-pm256_val.json ] || run $C/controls.py $E/mix24k/generator.yaml --tier mix24k --out $O/controls/mix24k-pm256_val.json
echo "[$(date -u +%H:%M:%S)] GAPS QUEUE DONE"
