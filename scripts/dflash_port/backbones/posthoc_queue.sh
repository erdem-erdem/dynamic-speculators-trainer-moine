#!/usr/bin/env bash
# Post-hoc dynamics (posthoc_dynamics.py) for a list of arms on one GPU; skips existing outputs.
#   scripts/dflash_port/backbones/posthoc_queue.sh GPU ARM|RECIPE.yaml [...]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
gpu=$1; shift
for item in "$@"; do
  case "$item" in *.yaml) recipe=$item; key=$(basename "$item" .yaml) ;; *) recipe=examples/dflash-lora/backbones/$item.yaml; key=$item ;; esac
  out=output/dflash-lora/backbones/posthoc/posthoc_$key.json
  [ -s "$out" ] && { echo "skip $key"; continue; }
  echo "[$(date -u +%T)] gpu=$gpu $key"
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/backbones/posthoc_dynamics.py "$recipe" --tier newmix24k --out "$out" 2>&1 | grep -E "posthoc\]|Error|Traceback" || echo "FAILED $key"
done
echo "[$(date -u +%T)] posthoc queue done"
