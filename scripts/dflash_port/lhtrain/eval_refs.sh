#!/usr/bin/env bash
# LHTRAIN Track A reference evaluations (2026-12-04): models that need no Track A training, run while A1-A5 train.
# Co-located on the trainer GPUs 2-4: those trainers wait on the shared extractor most of the time (GPU util 0-4 %).
#   base drafter (P=0) on GPU 3; static r64 NEWMIX-102K (P=0) on GPU 2; AMB r64 NEWMIX-102K (P 0..2048) on GPU 4.
# Splits: test, then OOD v4; recompute mode (D11 primary). Output: output/dflash-lora/lhtrain/eval/<name>/.
#   setsid nohup scripts/dflash_port/lhtrain/eval_refs.sh > output/dflash-lora/lhtrain/logs/eval_refs.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=output/dflash-lora/lhtrain/eval
LOGS=output/dflash-lora/lhtrain/logs/eval
mkdir -p "$OUT" "$LOGS"
RUNS=/workspace/yusuf/runs/dflash/newmix100k
one() {  # gpu name run periods
  local gpu=$1 name=$2 run=$3 periods=$4
  for split in test ood; do
    echo "[$(date -u +%T)] $name $split P=$periods on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py run --run "$run" \
      --split "$split" --periods "$periods" --mode recompute --out "$OUT/$name" >> "$LOGS/$name.log" 2>&1 \
      || echo "[$(date -u +%T)] $name $split FAILED"
  done
  .venv/bin/python scripts/dflash_port/lhtrain/refresh_eval.py merge --out "$OUT/$name" >> "$LOGS/$name.log" 2>&1
  echo "[$(date -u +%T)] $name DONE"
}
one 3 base base 0 &
one 2 static102k "$RUNS/newmix100k-static-lora-attn-r64-3ep-kl" 0 &
one 4 amb102k "$RUNS/newmix100k-amb-attn-r64-3ep-kl-pt256" 0,256,512,1024,2048 &
wait
echo "[$(date -u +%T)] REFS DONE"
