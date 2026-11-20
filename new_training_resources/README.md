# new_training_resources: prompt dataset curation playground

This directory is the workspace for building a new **English, 6-domain prompt dataset** (≈ 1M rows, 500K variant). The full
brief is `PROMPT_DATASET_GUIDE.md`; this file only covers paths, environment and working rules.

## Scope

- **In scope:** download, inspect, filter, template, deduplicate, sample, split and export prompts, with the reports the
  guide asks for.
- **Out of scope:** generating responses, filling hidden-state stores, training, evaluation, and any change to the code
  outside this directory (`src/`, `scripts/`, `examples/`, `dflash_port/`, `reporting/`). Another chat does those later.
- **No GPU jobs.** The GPUs are used by other processes. CPU only (224 cores, ≈ 2 TB RAM on this box; the container's
  memory limit is 512 GB, so keep total memory use well below that).

## Layout (create as needed)

```
new_training_resources/
  PROMPT_DATASET_GUIDE.md   brief (source of truth for what to build)
  README.md                 this file
  STARTER_PROMPT.md         the prompt that started the curation chat
  config.yaml               all quotas, thresholds, regexes, seed, 1M/500K switch
  scripts/                  all code
  data/raw/ data/processed/ data/final/   data (never committed)
  audit/                    audit samples (small; committed)
  inventory.json DECISIONS.md REPORT.md prompt_templates.md   (committed)
  .hf_cache/ .venv-curation/              caches and env (never committed)
```

## Environment

- Use a **separate virtual env** in this directory: `python3 -m venv .venv-curation` (Python 3.12), then install what you need
  (`datasets`, `pyarrow`, `pandas`, `datasketch`, `fasttext` or `langdetect`, `transformers` for the Qwen3 tokenizer, ...).
  Do not install into or change the repo's `.venv` / `.venv-vllm`; training uses them.
- Keep the Hugging Face caches here, on persistent storage:
  `export HF_HUB_CACHE=$PWD/.hf_cache/hub HF_DATASETS_CACHE=$PWD/.hf_cache/datasets`.
  Leave `HF_HOME` at its default so the existing login token (`/root/.cache/huggingface/token`) keeps working.
- **`/root` is reset when the container restarts** (the token goes with it). Never keep data or env under `/root`. If the
  token is gone or a dataset is gated, stop and ask the user (guide §12).
- `/workspace` is BeeGFS (≈ 27 TB free). It once gave `EBUSY` errors for many small cache files (a Triton cache); if
  that happens with the HF cache, move only the cache to local disk (`/` has ≈ 1.4 TB free, but it is not persistent) and
  log it in `DECISIONS.md`.
- Long jobs: run them in the background with logs under `logs/`, and make each stage resumable (skip outputs that already
  exist), so a container restart costs little.

## Git rules

- Commit scripts, `config.yaml`, `DECISIONS.md`, `REPORT.md`, `inventory.json`, `prompt_templates.md` and `audit/` at each
  checkpoint, locally only:
  `git -c user.name=erdem-erdem -c user.email=yusuf.erd.erdem@gmail.com commit ...`
  with the commit-message attribution line the session asks for.
- **Never commit data, caches or envs** (`data/`, `.hf_cache/`, `.venv-curation/`, `logs/`). They are excluded in
  `.git/info/exclude`. Check `git status` before every commit.
- Never push and never add remotes.

## When done

Final outputs are in `data/final/` with `REPORT.md`, `DECISIONS.md`, `inventory.json` and `prompt_templates.md`. The final
message should give the row counts per domain and split, the list of unresolved items, and every deviation from the guide.

## Versions and releases

| Version | Local data | Docs | Hugging Face (private) |
|---|---|---|---|
| v1 pool / mixes | `data/final/full_pool`, `default`, `default_x0.5` | `v1/PHASES.md`, `REPORT.md` | — |
| v2 refined pool (1,394,128) | `data/final/refined_pool`, `refined_1m` | `v2/PLAN.md`, `v2/PROGRESS.md`, `v2/REPORT.md` | `erdem-erdem/dyn-spec-train-1.4M` |
| v3 = v2 decontaminated against open-perfectblend (1,334,080) | `data/final/v3_refined_pool`, `v3_refined_1m` | `v3/PROGRESS.md`, `audit/perfectblend/REPORT.md` | `erdem-erdem/dyn-spec-train-1.4M-decontaminated` |

The dataset card of the latest release is `release/README.md` (built by `scripts/release/build_release.py` and
`figures.py`; it describes the build as one process, without version labels). The v2 card is in git history (09b0099).
