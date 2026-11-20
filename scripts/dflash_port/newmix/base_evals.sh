#!/usr/bin/env bash
# NEWMIX base-drafter evals on GPU 0 (user 2026-11-20): main val / test / OOD v4 via the matrix, then extended test
# and extended validation (--eval-rows eval_splits_200.json). No training, no HF push, no W&B.
set -euo pipefail
cd /workspace/yusuf/dyn-spec/dynamic-speculators-trainer
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python scripts/dflash_port/run_matrix.py examples/dflash-lora/matrices/newmix24k_base.yaml --no-hub --no-wandb
for mode in base_test base; do
  .venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/static_kl_r64_24k.yaml --tier newmix24k \
    --mode "$mode" --eval-rows examples/dflash-lora/newmix/eval_splits_200.json --no-hub --no-wandb
done
echo "BASE EVALS DONE"
