#!/usr/bin/env bash
# Drift check (2026-12-02): 1) HF extraction vs a stored NEWMIX entry (GPU 0); 2) base drafter τ by response
# position on the thinking eval answers (NEWMIX test + validation, OOD v4), 8 shards on GPUs 0-7; 3) summary.
#   setsid nohup scripts/dflash_port/longhorizon/drift.sh > output/dflash-lora/longhorizon/logs/drift.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
L=output/dflash-lora/longhorizon
out=$L/drift_base
mkdir -p "$out/logs"
# extraction check done separately: drift.py check --n 40 -> $out/check.txt
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/dflash_port/longhorizon/drift.py run --gen $L/evals_think \
    --group newmix-test,newmix-validation,ood-v4 --shard $g --nshards 8 --out "$out" > "$out/logs/shard$g.log" 2>&1 &
done
wait
echo "[$(date -u +%T)] shards done: $(ls $out/blocks_shard*.parquet 2>/dev/null | wc -l)/8"
.venv/bin/python scripts/dflash_port/longhorizon/drift.py summarize --out "$out" > "$out/summary.log" 2>&1
echo "[$(date -u +%T)] DRIFT DONE exit=$?"
