#!/usr/bin/env bash
# Drift check on Nemotron (2026-12-03): base z-lab drafter τ by position on the 2,400 Nemotron thinking pilot answers
# (r0002-100k train prompts, 600 per category), 8 shards on GPUs 0-7, then the summary. Same harness as drift.sh.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
L=output/dflash-lora/longhorizon
out=$L/drift_nemotron
mkdir -p "$out/logs"
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/dflash_port/longhorizon/drift.py run --gen $L/pilot_nemotron \
    --group nemotron --shard $g --nshards 8 --out "$out" > "$out/logs/shard$g.log" 2>&1 &
done
wait
echo "[$(date -u +%T)] shards done: $(ls $out/blocks_shard*.parquet 2>/dev/null | wc -l)/8"
.venv/bin/python scripts/dflash_port/longhorizon/drift.py summarize --out "$out" > "$out/summary.log" 2>&1
echo "[$(date -u +%T)] DRIFT DONE exit=$?"
