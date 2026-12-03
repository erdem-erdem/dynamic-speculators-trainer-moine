#!/usr/bin/env bash
# WINPROBE stage 4 (2026-12-03): wait for both SAE gate evaluations, then SAE window features on GPUs 4-7.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)/scripts/dflash_port/winprobe"
O=../../../output/dflash-lora/winprobe
until [ -f $O/sae/L18_eval.json ] && [ -f $O/sae/L34_eval.json ]; do sleep 20; done
echo "[$(date -u +%T)] SAE evals present; extracting"
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((4 + s)) ../../../.venv/bin/python extract_sae.py --shard $s --nshards 4 > $O/logs/sae_feats$s.log 2>&1 &
done
wait
echo "[$(date -u +%T)] SAE FEATS DONE: $(ls $O/feats/sae_shard*.npz 2>/dev/null | wc -l)/4"
