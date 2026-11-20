#!/usr/bin/env bash
# NEWMIX cross-evaluation (user 2026-11-20): Nemotron-trained checkpoints on NEWMIX test (main) + OOD v4.
#   scripts/dflash_port/newmix/xeval_old_checkpoints.sh GPU
# Outputs under /workspace/yusuf/runs/dflash/newmix-xeval/<old run name>/offline_eval/. No training, no HF, no W&B.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="${1:?gpu}"
OLD=/workspace/yusuf/runs/dflash
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix24k_static_lora.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/mix24k/mix24k-static-lora-attn-r32-3ep-kl --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix24k_static_lora.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/mix24k/mix24k-static-lora-attn-r32-3ep-kl --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix24k_generator.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/mix24k/mix24k-generator-attn-r32-3ep-kl --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix24k_generator.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/mix24k/mix24k-generator-attn-r32-3ep-kl --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/abl24k_static_kl_r64.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/abl24k/abl24k-static-lora-attn-r64-2ep-kl --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/abl24k_static_kl_r64.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/abl24k/abl24k-static-lora-attn-r64-2ep-kl --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/abl24k_generator_pt256_kl_r64.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/abl24k/abl24k-generator-attn-r64-2ep-kl-pt256 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/abl24k_generator_pt256_kl_r64.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/abl24k/abl24k-generator-attn-r64-2ep-kl-pt256 --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix100k_static_kl_r512.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/mix100k/mix100k-static-lora-attn-r512-3ep-kl --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix100k_static_kl_r512.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/mix100k/mix100k-static-lora-attn-r512-3ep-kl --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix100k_generator_pt256_kl_r64.yaml --tier newmix-xeval --mode test \
  --checkpoint-from $OLD/mix100k/mix100k-generator-attn-r64-3ep-kl-pt256 --no-hub --no-wandb
.venv/bin/python scripts/dflash_port/run_arm.py examples/dflash-lora/newmix/xeval/mix100k_generator_pt256_kl_r64.yaml --tier newmix-xeval --mode ood \
  --checkpoint-from $OLD/mix100k/mix100k-generator-attn-r64-3ep-kl-pt256 --ood-set output/dflash-lora/ood-v4 --no-hub --no-wandb
echo "XEVAL DONE"
