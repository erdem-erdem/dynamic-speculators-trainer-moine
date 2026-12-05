#!/usr/bin/env bash
# TTSCMP P6 (2026-12-05): harness TTS (ref targets, the authors' bs = 1 settings: lk, lr 1e-5, freq 1) on the base
# drafter, over the splits given, sharded over GPUS x PER_GPU processes. Use
# one process per GPU: each holds the target, the drafter, the TTS state and the answer states, up to ~42 GB on
# 32K rows; two per 80 GB GPU ran out of memory on 2026-12-05.
# Each process runs its shard of every split in order; the harness skips nothing, so rerun only failed shards.
# Resumed 2026-12-05 after the reboot, with a deadline (PLAN §9):
#   tts_harness.py prior --dir <split>/P0_<variant>     # earlier shards' rows -> shard_prior.json (merged as a shard)
#   GPUS="2 3 4 5 6 7" SPLITS="lhnewmix test lhood" EXTRA="--fused-adam --balance --stop-at <unix time>" ...
#   --balance: greedy longest-first shards by answer tokens, skipping shard_prior.json rows; --stop-at: stop taking
#   rows at that time and write what is done (the last split is the one that gets cut).
#   GPUS="3 4 5 6 7" PER_GPU=1 SPLITS="lhnewmix lhood test" setsid nohup scripts/dflash_port/ttscmp/run_harness.sh \
#       > output/dflash-lora/ttscmp/logs/harness_p6.log 2>&1 &
# Then: tts_harness.py merge --out output/dflash-lora/ttscmp/eval/tts_base (per split / variant directory).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
GPUS=(${GPUS:-3 4 5 6 7})
PER_GPU=${PER_GPU:-1}
SPLITS=${SPLITS:-lhnewmix lhood test}
EXTRA=${EXTRA:-}
OUT=${OUT:-output/dflash-lora/ttscmp/eval/tts_base}
N=$((${#GPUS[@]} * PER_GPU))
SHARDS=(${SHARDS:-$(seq 0 $((N - 1)))})  # a subset of the shards (GPU of shard s: GPUS[s % len])
pids=()
for s in "${SHARDS[@]}"; do
  g=${GPUS[$((s % ${#GPUS[@]}))]}
  (
    for split in $SPLITS; do
      echo "[$(date -u +%T)] shard $s/$N GPU $g: $split start"
      CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/dflash_port/ttscmp/tts_harness.py run --split "$split" \
        --shard "$s" --nshards "$N" --out "$OUT" $EXTRA
      echo "[$(date -u +%T)] shard $s/$N GPU $g: $split exit $?"
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"
echo "HARNESS DONE $(date -u +%T)"
