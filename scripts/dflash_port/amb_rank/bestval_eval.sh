#!/usr/bin/env bash
# AMB rank sweep: test + OOD v4 at the best-validation update (GENDIAG snapshot), when it is not the final update.
#   scripts/dflash_port/amb_rank/bestval_eval.sh RECIPE UPDATE GPU [--dry-run]
# The snapshot ({"update", "model"}: the generator state_dict, same keys as checkpoint.pt) is exposed as the
# checkpoint of a pseudo run root (symlinks to the finished run's configuration / result / recipe), then evaluated
# with run_arm --checkpoint-from (arm / LoRA / drafter equality checked) into a separate output root, so the final
# test / OOD records of the run are never touched. No HF, no W&B.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
recipe=${1:?recipe}; update=$(printf %05d "${2:?update}"); gpu=${3:?gpu}; dry=${4:-}
name=$(.venv/bin/python -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['name'])" "$recipe")
run=/workspace/yusuf/runs/dflash/newmix100k/$name
rank=$(echo "$name" | sed -E 's/.*-r([0-9]+)-3ep.*/\1/')
snap=${SNAPSHOT:-/workspace/yusuf/runs/amb_rank/gendiag/r$rank/snapshots/u$update.pt}
src=/workspace/yusuf/runs/amb_rank/bestval_src/$name-u$update
out=/workspace/yusuf/runs/amb_rank/bestval/u$update
[ -f "$snap" ] || { echo "missing snapshot $snap"; exit 1; }
mkdir -p "$src/pretraining/$(basename "$src")" "$src/inputs" "$out"
p=$src/pretraining/$(basename "$src")
ln -sfn "$snap" "$p/checkpoint.pt"
ln -sfn "$run/pretraining/$name/configuration.json" "$p/configuration.json"
ln -sfn "$run/pretraining/$name/result.json" "$p/result.json"
ln -sfn "$run/inputs/training_recipe.resolved.yaml" "$src/inputs/training_recipe.resolved.yaml"
ln -sfn "$run/run_record_train.json" "$src/run_record_train.json"
export CUDA_VISIBLE_DEVICES=$gpu
common=(--tier newmix100k --output-root "$out" --checkpoint-from "$src" --no-hub --no-wandb $dry)
.venv/bin/python scripts/dflash_port/run_arm.py "$recipe" --mode test "${common[@]}"
.venv/bin/python scripts/dflash_port/run_arm.py "$recipe" --mode ood --ood-set output/dflash-lora/ood-v4 "${common[@]}"
