# AMB full-data online run — plan and decisions (2026-11-28)

User 2026-11-28: generate Qwen3-8B responses for the whole 6-domain dataset, then train the AMB core generator r64
for 3 epochs on it with **online** activations (vLLM extractor, no store), W&B + HF, unattended; Claude starts the
training without further prompting once responses are done. Evidence and status: `PROGRESS.md`; open items `TODO.md`.

**One command (safe to rerun, resumes every phase):**

    scripts/dflash_port/amb_full/run.sh            # logs: /workspace/yusuf/runs/amb_full/full/launcher.log

## 1. Data

| item | decision | evidence |
|---|---|---|
| prompts | `erdem-erdem/dyn-spec-train-1.4M-decontaminated` @ `ecc8ccf` (v4; local copy `new_training_resources/data/final/v4_refined_pool`): train 1,195,092 / validation 18,000 / test 18,000 | split counts read 2026-11-28 |
| responses | did not exist beyond NEWMIX `n0001-102k` (107,100 rows); HF dataset has user turns only | `messages` roles = (`user`,) on all rows checked |
| new release | `n0002-full` = every train row, 1,000-row subsets in dataset `sample_order` (formal round-robin SQL/Lean/TikZ), last subset per category partial; 1,198 subsets | `scripts/dflash_port/amb_full/build_full_release.py` |
| reuse | subsets 0–16 (train + 50 held-out each) identical to n0001 row by row (ids, membership, prompt tokens, caps; packaged parquet byte-identical) → all 107,100 n0001 responses reused, 1,093,092 generated | `select` + `pkgtest` checks |
| validation / test | the NEWMIX rows (`newmix/eval_splits.json`: validation subsets {0,2}, test {1,3}, 100 + 100 per category), so results compare with NEWMIX 24K/102K and AMB | same pool block as `amb_r64_24k.yaml` |
| disjointness | train vs validation/test: 0 shared ids, 0 identical `messages` over all 1,195,092 train rows | `select` log |
| OOD | OOD v4 (`output/dflash-lora/ood-v4`), as before | matrix |

## 2. Responses (decoding = NEWMIX 102K exactly)

Qwen3-8B @ b968826d, `launch_vllm.py responses --strict-provenance` (provenance per shard under
`output/dflash-lora/newmix/release-work/n0002-full/provenance-*`), chat template thinking off, `sample`: T 0.7,
top-p 0.8, top-k 20, seed 0, max tokens min(4096, 8192 − prompt), `--generation-config vllm`, 0.85 GPU memory,
256 sequences (`newmix/generate_responses.sh`, unchanged). Two shards (GPU 0 / GPU 1), 2,000-row chunks kept on
disk → resumable. **Estimate: 1,093,092 rows at the n0001 rate (107,100 in 83 min on 2 GPUs = 21.5 rows/s) ≈ 14 h.**

## 3. Training (identical to `newmix/amb_r64_24k.yaml` except the rows below)

Same: AMB core parameterization (A, B r64 static float32 masters; M(x) = I + g(x) per module, per_type heads), trunk
decoder 256 / condition 32, all q/k/v/o of the 5 drafter layers, KL + D-PACE recipe (`training_recipe_kl_r64.yaml`),
lr 1e-4 constant after 100 warmup updates, weight decay 0.01, clip 0.85, 18 episodes (one row each) per update,
seed 20261109, same sampler (`EpisodeSchedule`), same eval rows.

| deviation | value | why |
|---|---|---|
| data | release `n0002-full` (training recipe copy with `hub.release: n0002-full`) | the task |
| activations | online (`online.activation_store: null`), extractor on GPU 1 with the store-fill vLLM flags | user; equivalence checked (PROGRESS 2026-11-28) |
| updates | 3 × 1,195,092 / 18 = **199,182** | "3 epochs" defined as in AMB (updates = 3 × rows / 18) |
| per-domain repeats | sampler draws the domain uniformly, so over 199,182 updates each domain gets 597,546 rows: math rows ≈ 2.0×, formal ≈ 4.5× | kept for comparability with AMB/NEWMIX (equal-domain sampling); recorded |
| validation interval | 2,500 (was 250) | 600-row validation ≈ 1 min; 797 validations would add ≈ 13 h |
| HF snapshot interval | 5,000 (was 500) | each snapshot is a new `step-*` folder; 40 snapshots instead of 400 |
| checkpoint interval | 500 (unchanged) | ≤ 500 updates (≈ 20 min) lost on a crash |
| GENDIAG | on: every 250 updates + snapshots at 2.5K, 10K, 25K, …, 175K (env flags, identity unchanged) | analysis protocol (artifact VxiBodqB…): per-group grad / step / update ratio, probe spread; snapshots for ρ / PR / swap gaps over training |
| HF visibility | private (repo pre-created private by the launcher; refuses to upload into a public repo) | user |

Not covered by existing instrumentation: per-update loss-change allocation along the trajectory (GENDIAG records
gradient and step per group every 250 updates; `posthoc_dynamics.py` gives the straight-path split after training).

## 4. Online extraction sizing

- Training consumes ≈ 8.4 rows/s (18 rows per ≈ 2.14 s update in AMB 100K); the extractor with the store-fill flags
  delivered 11.4–12.2 rows/s during the NEWMIX store fills (incl. writing the store) → ≈ 1.4× headroom; measured
  again in the launcher smoke (PROGRESS).
- RAM cache 120 GiB (common.yaml), as in the 100K runs; host 512 GB cgroup. Transient hidden-state files in
  `/tmp/speculators-dflash-online-<name>` (overlay disk, 1.2 TB free).
- Online runs are not bit-reproducible run to run (bf16 batch-composition effects in extraction, ≤ ~1e-3 relative
  on a few short rows); resume still restores weights, optimizer, RNG and data order.

## 5. Resumability

- Trainer: `checkpoint.pt` every 500 updates (weights, AdamW, progress, history, torch + CUDA RNG); the data order is
  a function of (seed, update), so a rerun continues exactly; identity mismatch refuses to resume. W&B resumes the
  same run id (`resume="allow"`). HF snapshot retried on restart.
- Launcher: on a matrix failure (trainer crash, extractor crash → trainer error) it stops / restarts the extractor
  and reruns the matrix (completed entries skipped) up to 30 times. A lock prevents two launchers.
- Container / machine restart: everything stops; rerun the one command. `/root` resets: log in again (`wandb login`,
  `hf auth login`) or export `WANDB_API_KEY` / `HF_TOKEN` first — preflight refuses otherwise.
- Responses: finished 2,000-row chunks persist; a rerun regenerates only missing rows.

## 6. After training (in the launcher)

`run_matrix` entries: train → eval (validation, offline M4×M7 etc.) → test → OOD v4; private publish
(`push_matrix.py --visibility private`); reading controls (`gendiag/controls.py`, 100 rows/category) and
`backbones/posthoc_dynamics.py`. Comparison with static r64, big generator, AMB 24K/102K: from those outputs into
`reporting/dflash/` after the run (not automated).

## 7. Estimate (updated 2026-11-28 12:50 from the smokes)

| phase | time |
|---|---|
| responses (2 GPUs, 1,093,092 rows) | ≈ 14 h (first chunk extrapolates to 22 h) |
| package + recipes + extractor start + data load | ≈ 0.7 h |
| prompt summaries (1.2M prompts, once; cached for resumes) | ≈ 7 h |
| training 199,182 updates × ≈ 3.4 s (smoke steady state, tuned online client) | ≈ 188 h (7.8 days) |
| validations (80 × ≈ 1 min) + GENDIAG (≈ 17 min) | ≈ 1.5 h |
| eval / test / OOD / analyses / publish | ≈ 3 h |
| **total** | **≈ 9 days** (my first estimate, 6.5 days, assumed the offline 2.14 s/update + 14 %) |

Bottleneck: the online data path inside the trainer process (≈ 1.2 s data wait per update; the extractor GPU is not
saturated). Online settings are not part of the run identity, so a faster client can be swapped in on a resume.
