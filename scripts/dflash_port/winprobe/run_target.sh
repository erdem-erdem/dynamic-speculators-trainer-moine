#!/usr/bin/env bash
# WINPROBE stage 1 (2026-12-03): target window features, 4 shards on GPUs 4-7 (the only GPUs allowed).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)/scripts/dflash_port/winprobe"
O=../../../output/dflash-lora/winprobe
mkdir -p $O/logs
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4 + s)) ../../../.venv/bin/python extract_target.py --shard $s --nshards 4 > $O/logs/target_shard$s.log 2>&1 &
done
wait
echo "[$(date -u +%T)] TARGET DONE: $(ls $O/feats/target_shard*.npz 2>/dev/null | wc -l)/4"
