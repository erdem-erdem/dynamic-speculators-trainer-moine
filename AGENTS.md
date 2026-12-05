# Speculators — Agent Guide

## DFlash generator port (active work)

Porting the fork's LoRA generator from EAGLE-3 to DFlash. Start at `dflash_port/PROGRESS.md`. **GENDIAG (2026-11-16) in progress: `dflash_port/GENDIAG_STATUS.md` (resume steps).** It covers status
and rules and links to `FINDINGS.md`, `GUIDE_CORRECTED.md`, `PLAN.md` and the detailed `notes/`.

- **New directions (2026-11-18):** `reporting/dflash/experiment_suggestions/plan_new_directions_2026-11-18.md`. A new 6-domain prompt dataset is curated in `new_training_resources/` (its own README; that chat touches nothing else).
- **To set up a GPU box and run** (environments, data, models, store fill, smoke, training, evaluation): `examples/dflash-lora/QUICKSTART.md`.
- **Planned experiments and ablations, their order and status** (living document): `dflash_port/EXPERIMENT_MATRIX.md`.
- **Per-experiment reports** (one Markdown file each, filled after runs): `reporting/dflash/`.
- **Backbone comparison (done 2026-11-27):** report `reporting/dflash/BACKBONES.md`, page https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj (source `reporting/dflash/pages/backbones/`), working record `dflash_port/backbones/` (PLAN with decisions §10, PROGRESS). 8 token backbones ≈ static; contrastive λ 0.1 passes the reading gate at equal τ.
- **Future directions and experiment ideas (one index, status + source):** `reporting/dflash/FUTURE_DIRECTIONS.md`. Latest results: `reporting/dflash/AMB.md` (five-way comparison on NEWMIX).
- **AMB full data (done 2026-12-05):** AMB r64 on all 1.2M NEWMIX rows, online extraction, 199K updates: report `reporting/dflash/AMB_FULL.md`, page https://claude.ai/artifact/A7aV5hxkKEBDPXFZoohQv2, working record `dflash_port/amb_full/`. Test τ +0.144 over AMB r64 100K (equal to it at equal updates).
- **AMB rank sweep (done 2026-12-02):** report `reporting/dflash/AMB_RANK.md`, page https://claude.ai/artifact/E1JJncCzaN1juggdxmj81r (source `reporting/dflash/pages/amb_rank/`), working record `dflash_port/amb_rank/`. r4–r1024: quality rises to r256–r512, then flat.
- **WINPROBE (2026-12-03):** report `reporting/dflash/WINPROBE.md`, page https://claude.ai/artifact/GDyMVtr32cteNiGWWyqEWd (source `reporting/dflash/pages/winprobe/`), working record `dflash_port/winprobe/` (PLAN, TODO, PROGRESS), code `scripts/dflash_port/winprobe/`. What 512–2,048-token windows of Nemotron thinking answers hold in target states, UltraBERT-150M/380M, TopK SAE 2×/4× and an MLP 2× up-projection.
- **Storage and activation stores (inventory, sizes, sources, how to recreate; living):** `dflash_port/STORAGE.md`.
- **TTSCMP (2026-12-05, in progress):** trained models on the drift page + Test-Time Speculation baseline. `dflash_port/ttscmp/` (PLAN, TODO, PROGRESS), code `scripts/dflash_port/ttscmp/`. LHTRAIN page: https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z (source `reporting/dflash/pages/lhtrain/`).
- **LHTRAIN (done 2026-12-05):** long-horizon refreshing generator (Track A, A1–A5 on thinking cut-point data; report `reporting/dflash/LHTRAIN.md`: long thinking training removes the drift by itself, refreshed generators +0.1–0.2 τ over the static adapter) and 24K generator inputs (Track B; report `reporting/dflash/FEAT24K.md`). Working record `dflash_port/lhtrain/` (PLAN, TODO, PROGRESS), code `scripts/dflash_port/lhtrain/`, `scripts/dflash_port/feat24k/`.
- **THINKDATA (2026-12-03):** thinking-mode Qwen3-8B answers (T 0.6, 32K cap) for 100K Nemotron train + 600 val + 600 test + OOD v4: release `datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k`, report `reporting/dflash/THINKDATA.md`, HF (private) `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1`, working record `dflash_port/thinkdata/`, code `scripts/dflash_port/thinkdata/`. The training code's 8K length limits must be lifted before use.

## Provenance

Training, eval, and vLLM-launch scripts write reproducibility artifacts so runs can be recreated later.

- **Training** (`src/speculators/train/utils.py`): `save_train_command()` writes `train_command.txt` (timestamp, git SHA, world size, package versions, full argv) and `speculators.patch` (uncommitted diff) into the checkpoint directory.
- **Eval** (`scripts/evaluate/evaluate.py`): `save_eval_provenance()` writes `eval_command.txt` (timestamp, git SHA, package versions, full argv) into the output directory.
- **vLLM launch** (`scripts/launch_vllm.py`): `_save_vllm_provenance()` writes `vllm_command.txt`, `vllm.patch`, and `checkpoint_sha256.txt` (plus `drafter_checkpoint_sha256.txt` in eval mode) — but **only when `--provenance-dir` is passed**. Three subcommands:
  - `launch_vllm.py responses MODEL`: target response generation without hidden-state extraction.
  - `launch_vllm.py train MODEL` (default): hidden-states extraction for training data generation.
  - `launch_vllm.py eval MODEL --spec-model DRAFTER`: speculative decoding serving for evaluation.

**Always pass `--provenance-dir` when running `scripts/launch_vllm.py`** — point it at the associated run's output/checkpoint directory (e.g. `--provenance-dir <output_dir>`) so the vLLM provenance is co-located with the training/eval it belongs to.

When publishing a model or eval results (HuggingFace, GitHub comments, etc.), always include the provenance artifacts (`train_command.txt`, `eval_command.txt`, `vllm_command.txt`, `checkpoint_sha256.txt`, `drafter_checkpoint_sha256.txt`, patches) so the run can be reproduced.

## Reporting

Keep Markdown experiment records as the working documentation. Update the
LaTeX report under `reporting/` only when the user explicitly requests a report
or an extension; do not generate daily or automatic reports. Follow
`reporting/README.md`: distinguish measurements, implementation status, and open
questions, preserve evidence limitations, and avoid final conclusions.
