#!/usr/bin/env bash
# GENDIAG: remaining analyses after all training finished (GPUs free; no memory cap).
#   scripts/dflash_port/gendiag/queue_final.sh GPU NAME [NAME ...]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
gpu="$1"; shift
export CUDA_VISIBLE_DEVICES="$gpu" GENDIAG_MEM_FRACTION=0.95 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=/workspace/yusuf/runs/dflash/gendiag; E=examples/dflash-lora; C=scripts/dflash_port/gendiag
run() { echo "[$(date -u +%H:%M:%S)] $*"; .venv/bin/python "$@" || echo "[$(date -u +%H:%M:%S)] FAILED: $*"; }
for name in "$@"; do
  recipe=$E/gendiag/generator_$name.yaml; snaps=$O/diag/$name/snapshots; mkdir -p $O/snapshots/$name
  [ -f $O/controls/gd-${name}_val.json ] || run $C/controls.py $recipe --tier gendiag --out $O/controls/gd-${name}_val.json
  [ -f $O/direction/gd-${name}_val.json ] || run $C/direction.py $recipe --tier gendiag --per-subset 20 --out $O/direction/gd-${name}_val.json
  [ -f $O/internals/gd-$name.json ] || run $C/internals.py $recipe --tier gendiag --per-category 32 --grad-rows 32 --out $O/internals/gd-$name.json
  for u in 00050 00200 00700 01333 02000; do
    [ -f $snaps/u$u.pt ] || continue
    [ -f $O/snapshots/$name/internals_u$u.json ] || run $C/internals.py $recipe --tier gendiag --snapshot $snaps/u$u.pt --per-category 32 --grad-rows 32 --out $O/snapshots/$name/internals_u$u.json
    [ -f $O/snapshots/$name/controls_u$u.json ] || run $C/controls.py $recipe --tier gendiag --snapshot $snaps/u$u.pt --per-subset 20 --quick --out $O/snapshots/$name/controls_u$u.json
  done
done
echo "[$(date -u +%H:%M:%S)] FINAL QUEUE GPU$gpu DONE"
