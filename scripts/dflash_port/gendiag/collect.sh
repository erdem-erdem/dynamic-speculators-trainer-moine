#!/usr/bin/env bash
# GENDIAG: collect τ results of every finished gendiag run + references (vs static r32).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
R=/workspace/yusuf/runs/dflash; G=$R/gendiag/gendiag-generator-attn-r32-2ep-kl
args=(static_r32=$R/abl24k/abl24k-static-lora-attn-r32-2ep-kl static_r512=$R/abl24k/abl24k-static-lora-attn-r512-2ep-kl)
for n in pt256 pm256 pt256-twin pm256-twin pt256-fp32 pm256-fp32 pt256-fp32-centred pt64 pm64 pt1024; do
  grep -q '"status": "completed"' $G-$n/run_record_test.json 2>/dev/null && args+=("${n//-/_}=$G-$n")
done
.venv/bin/python scripts/dflash_port/abl24k_collect.py --out $R/gendiag/results.json --base $R/math10k/math10k-base --reference static_r32 "${args[@]}"
