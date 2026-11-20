#!/usr/bin/env bash
# NEWMIX reading controls (GENDIAG phase A controls.py) for the generators, after both training lanes are done
# (so they never compete with training for host RAM / GPU memory). 24K generator on GPU 0, 102K generator on GPU 1.
#   nohup scripts/dflash_port/newmix/queue_controls.sh > /workspace/yusuf/runs/newmix/controls.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
L=/workspace/yusuf/runs/newmix/lanes
until grep -q "all matrices done" $L/lane0.log && grep -q "all matrices done" $L/lane1.log; do sleep 120; done
echo "[$(date -u +%H:%M:%S)] lanes done; starting controls"
OUT=output/dflash-lora/newmix/controls; mkdir -p $OUT
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/dflash_port/gendiag/controls.py examples/dflash-lora/newmix/generator_pt256_kl_r64_24k.yaml \
  --tier newmix24k --out $OUT/controls_24k.json --split val --per-category 100 > /workspace/yusuf/runs/newmix/controls_24k.log 2>&1 &
p0=$!
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/dflash_port/gendiag/controls.py examples/dflash-lora/newmix/generator_pt256_kl_r64_100k.yaml \
  --tier newmix100k --out $OUT/controls_100k.json --split val --per-category 100 > /workspace/yusuf/runs/newmix/controls_100k.log 2>&1 &
p1=$!
wait $p0; e0=$?; wait $p1; e1=$?
echo "[$(date -u +%H:%M:%S)] CONTROLS DONE exit 24k=$e0 100k=$e1"
