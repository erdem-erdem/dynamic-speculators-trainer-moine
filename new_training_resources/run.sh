#!/usr/bin/env bash
# Run a pipeline script with the repo .venv plus the side-installed extras (fasttext, datasketch, scipy).
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.venv-curation/lib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_CACHE="$PWD/.hf_cache/hub" HF_DATASETS_CACHE="$PWD/.hf_cache/datasets"
exec ../.venv/bin/python "$@"
