#!/usr/bin/env bash
# Run a pipeline script with the repo .venv plus the side-installed extras (fasttext, datasketch, scipy).
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.venv-curation/lib${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE="$PWD/.hf_cache/hub" HF_DATASETS_CACHE="$PWD/.hf_cache/datasets"
exec ../.venv/bin/python "$@"
