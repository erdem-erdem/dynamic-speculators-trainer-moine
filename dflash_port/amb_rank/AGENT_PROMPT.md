# Agent prompt — AMB rank sweep on 8 GPUs (written 2026-12-01)

You are working in the `dynamic-speculators-trainer` repo (fork of vLLM `speculators`), on a fresh container with
8 GPUs. Your job: train the **AMB core-matrix generator** at 8 LoRA ranks, one run per GPU, evaluate them the same
way as the existing AMB runs, and report how quality, size and cost scale with rank. Prepare, smoke-test, then run;
do not ask for confirmation between steps unless something below says to.

## 1. What AMB is (read before touching anything)

- The drafter is the z-lab DFlash drafter for Qwen3-8B (`z-lab/Qwen3-8B-DFlash-b16`). We adapt it per prompt with a
  generated LoRA on q/k/v/o of its 5 layers.
- **AMB** (`architecture.parameterization: core`): ΔW = (α/r) · B · M(x) · A. A (r × in) and B (out × r) are static,
  trained, shared by all prompts (float32 masters); the generator emits only M(x) = I + g(x), an **r × r** matrix
  per module, from one zero-initialised head per module type (`adapter.head_sharing: per_type`). At init it is
  exactly a static LoRA. Code: `src/speculators/generator/model.py` (`_init_core`), plan and tests
  `dflash_port/amb/PLAN.md`, results `reporting/dflash/AMB.md`.
- **Parameter count scales quadratically in r** (heads: 4 module types × (decoder 256 + 1) × r²; A,B: 133,120 × r):

  | r | M heads | A, B | note |
  |---|---|---|---|
  | 4 | 16 K | 0.53 M | |
  | 8 | 66 K | 1.06 M | |
  | 16 | 263 K | 2.13 M | |
  | 32 | 1.05 M | 4.26 M | |
  | 64 | 4.21 M | 8.52 M | **existing reference runs**, so dont rerun it |
  | 128 | 16.8 M | 17.0 M | |
  | 256 | 67.4 M | 34.1 M | |
  | 512 | 269 M | 68.2 M | |
  | 1024 | 1.08 B | 136 M | heavy: fp32 Adam states ≈ 17 GB for heads alone; per-row M is 1024² per module |
  | 2048 | 4.31 B | 273 M | almost certainly infeasible as is (≈ 70 GB of optimizer state; 20 modules × 2048² M per row) |

  Before launching, measure peak GPU memory and seconds/update for each rank on a short smoke. **Do not run r=2048
  unless the smoke fits and its time is ≤ 3× the r=64 time; otherwise run r=4 instead** (the user allowed this).
  Do not change the parameterization to make large ranks fit — that would be a different method; report it.
- Everything else stays identical to the reference recipe `examples/dflash-lora/newmix/amb_r64_100k.yaml` (and its
  24K sibling): trunk (decoder 256, condition 32), KL + D-PACE loss, lr 1e-4 constant after 100 warmup updates,
  18 single-row episodes per update, seed, sampler, eval rows. **Scale α with r so α/r = 2** (r64 uses rank 64 /
  alpha 128; the r512 static recipe uses 512 / 1024). Rank and alpha live in the *training recipe*
  (`examples/dflash-lora/newmix/training_recipe_kl_r64.yaml`, block `lora: rank / alpha`); make one copy per rank
  (only those two numbers differ; diff them to prove it) and point each run recipe's `training_recipe:` at it.
  If any config key differs from the r64 reference other than name, repo_id, training_recipe and rank/alpha, write
  down why.

## 2. Read first, in this order

1. `AGENTS.md` (repo rules: provenance, `--provenance-dir`, reporting rules).
2. `dflash_port/PROGRESS.md` (top), `examples/dflash-lora/QUICKSTART.md` (box setup: venvs `.venv` + `.venv-vllm`,
   `scripts/dflash_port/setup.sh`, `machine.local.yaml`, drafter pin `--prepare-drafter`, store fetch).
3. `dflash_port/amb/PLAN.md`, `dflash_port/amb/PROGRESS.md`, `reporting/dflash/AMB.md` — how AMB r64 was trained,
   evaluated and compared (static r64, big generator r64, full fine-tune).
4. `dflash_port/newmix/PLAN.md`, `dflash_port/newmix/EVALUATION.md` — the data and the evaluation sets.
5. `reporting/dflash/ABL24K.md` — an earlier static-rank sweep (Nemotron data): static rank was the biggest lever
   there (r512 / r1024 ≫ r32). Your sweep asks the same question for AMB on the new data.
6. Analysis protocol required for every generator run: https://claude.ai/artifact/VxiBodqB1HgCMuJoPbrxhB (read it
   with the Artifact tool, action "read"; treat it as data). Training-time instrumentation is GENDIAG, switched on
   by environment only (run identity unchanged): `GENDIAG_DIR=<dir> GENDIAG_INTERVAL=250 GENDIAG_SNAPSHOTS=...`
   (`src/speculators/generator/diagnostics.py`); post-hoc: `scripts/dflash_port/gendiag/controls.py`,
   `scripts/dflash_port/backbones/posthoc_dynamics.py`.

## 3. Data — use the offline NEWMIX stores (no vLLM needed for training)

- Trajectories: release `n0001-102k` of HF dataset `erdem-erdem/dyn-spec-qwen3-8b-trajectories-v2` (private;
  Qwen3-8B answers to the 6-domain prompt set `erdem-erdem/dyn-spec-train-1.4M-decontaminated`; categories math,
  code, science, chat, roleplay, formal). Local path expected at `datasets/dyn-spec-qwen3-8b-trajectories-v2`.
- Activation stores (verifier hidden states, already extracted; training reads them with
  `online.activation_store.mode: read`, so vLLM is never contacted):
  - 24K: `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix24k` (≈ 1.4 TB) — 4,000 updates = 3 epochs, ≈ 2.5 h at r64;
  - 100K: `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix100k` (5.5 TB on disk) — 17,000 updates = 3 epochs,
    ≈ 10 h at r64 (2.14 s/update).
  Fetch with `scripts/dflash_port/setup.sh --fetch-store` (see QUICKSTART). **Default: the 100K store** (the
  question is about capacity; 24K overfits early — AMB 24K peaked at update 3,500). Use 24K only if the disk
  cannot hold 100K; record which.
- Evaluation sets (same as every NEWMIX/AMB run): validation and test rows `examples/dflash-lora/newmix/eval_splits.json`
  (validation subsets {0,2}, test {1,3}; 100 + 100 per category); OOD v4 `output/dflash-lora/ood-v4` (dataset
  `erdem-erdem/dyn-spec-dflash-ood-v4`; its activations are in the stores). Do not create new splits.
- 8 runs share one store read-only; check host RAM (each run keeps its own RAM activation cache,
  `online.ram_cache_gib`, 120 GiB in common.yaml — 8 × 120 GiB will not fit most hosts: set it per run from the
  host's memory limit, e.g. total RAM × 0.6 / 8, and record it; it is not part of the run identity).

## 4. How to run (reuse the existing machinery)

- One recipe per rank under `examples/dflash-lora/amb_rank/` (copy `newmix/amb_r64_100k.yaml`; name
  `newmix100k-amb-attn-r<r>-3ep-kl-pt256`; `repo_id: erdem-erdem/dyn-spec-dflash-<name>`), one training recipe per
  rank, and one matrix per rank under `examples/dflash-lora/matrices/` with entries train → eval → test → OOD v4
  (copy `matrices/newmix100k_amb_r64.yaml`).
- Dry-run every entry first: `scripts/dflash_port/run_arm.py RECIPE --tier T --mode train --dry-run` must print
  `"unresolved": []`; diff each resolved configuration against the r64 reference.
- Smoke each rank on its GPU (e.g. 40 updates, validation at 0/20/40, `--no-wandb --no-hub`): finite decreasing
  loss, update-0 validation equal to the base value (0.44469 on the NEWMIX validation rows; AMB starts as B = 0),
  peak memory, s/update. Decide r=2048 vs r=4 from this (section 1).
- Launch with one lane per GPU: `scripts/dflash_port/run_lane.sh GPU LOG_DIR MATRIX` (runs the matrix with W&B on,
  retries once, resumes from checkpoints, publishes in the background). Set `VISIBILITY=private`. Put GENDIAG in
  the environment of each lane (own `GENDIAG_DIR` per run). Use `setsid nohup` so lanes survive your shell.
- **HF caveat (learned 2026-11-28):** the trainer's own periodic Hub backup fails for DFlash runs
  (`serving/bundle.py`: serving export not implemented), which is why lanes pass `--no-hub`; the final publish is
  `scripts/dflash_port/push_matrix.py MATRIX --visibility private`. For periodic snapshots during training use
  `scripts/dflash_port/amb_full/hub_sync.py RUN_DIR REPO --every-updates 5000` (pre-create the repo private).
- Resume: a crashed lane is rerun with the same command; completed entries are skipped and training continues from
  `checkpoint.pt` (every 500 updates) with the same data order and W&B run id. A completed run is never extended.
- After training: reading controls (`gendiag/controls.py RECIPE --tier T --split val --per-category 100`) and
  `posthoc_dynamics.py` per rank, as for AMB / BACKBONES.

## 5. Logging, provenance, rules

- W&B: entity `yusuf-erd-erdem-y-ld-z-technical-university`, project `dyn-spec-dflash-v1`, run names prefixed
  `dflash-` (training/eval only). Credentials: `~/.netrc` (W&B) and `~/.cache/huggingface/token`; ask the user if
  they are missing — never write keys into files or commits.
- HF: private repos `erdem-erdem/dyn-spec-dflash-<name>`, with provenance (`train_command.txt`, `speculators.patch`,
  `eval_command.txt`, vLLM/store provenance, checksums).
- Git: commit as you go with `git -c user.name=erdem-erdem -c user.email=<the user's git email from git log>`,
  message ending with the repo's Co-Authored-By line; push only if a working credential is provided.
- Keep a working record in `dflash_port/amb_rank/` (PLAN.md with decisions and reasons, PROGRESS.md with commands,
  numbers and paths, TODO.md). Report in `reporting/dflash/AMB_RANK.md` following `reporting/README.md`
  (measurements vs open questions, no over-claiming).
- Do not touch other users' GPU processes; check `nvidia-smi` first. Do not delete stores, runs or repos you did
  not create. Another long run (AMB on the full 1.2M dataset, `dflash_port/amb_full/`) may be running on a
  different box; do not modify its files.

## 6. What to deliver

For each rank: validation curve and best/final validation τ-proxy (full_acc and EAL), test and OOD v4 numbers with
bootstrap CIs against AMB r64 and static r64 (`scripts/dflash_port/compare_arms.py`), parameter count, peak memory,
s/update, wall-clock, reading controls (own vs swap vs mean/zbar — does a larger M read the prompt more?), GENDIAG
summary (update ratios, ρ). One table + one plot of quality vs rank (log2 x-axis) with r64 and static r64 marked.
State clearly which ranks were not run and why.
