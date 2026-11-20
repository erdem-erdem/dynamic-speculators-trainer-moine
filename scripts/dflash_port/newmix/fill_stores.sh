#!/usr/bin/env bash
# NEWMIX store fills (user 2026-11-20). One lane per store:
#   scripts/dflash_port/newmix/fill_stores.sh 24k   # GPU 0, port 8000
#   scripts/dflash_port/newmix/fill_stores.sh 100k  # GPU 1, port 8001
# Fills the extended recipe (train pool + 200 + 200 eval rows per category; covers the main 100 + 100 recipe) with
# the online == offline check on 32 rows, then the OOD v4 rows. Reruns extract only missing entries.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
size="${1:?24k|100k}"
case "$size" in 24k) gpu=0; port=8000 ;; 100k) gpu=1; port=8001 ;; *) exit 2 ;; esac
recipe=examples/dflash-lora/newmix/store_${size}_ext.yaml
scripts/dflash_port/fill_store.sh "$recipe" --gpu "$gpu" --port "$port" --compare 32
scripts/dflash_port/fill_store.sh "$recipe" --gpu "$gpu" --port "$port" --compare 0 --ood output/dflash-lora/ood-v4
echo "FILL ${size} DONE"
