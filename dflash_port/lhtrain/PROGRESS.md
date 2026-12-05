# LHTRAIN progress

## 2026-12-04
- Storage estimate for a store of the 100K thinking data, and an inventory of all existing stores:
  [`../STORAGE.md`](../STORAGE.md). A raw store would be 38.5 TB (24 TB free); a projected one 12.8 TB.
- Checked in code: one vLLM extractor can serve several trainers. Request files are `{request id}.safetensors` and
  each trainer deletes only its own. Online files are per request and never shared; only a disk store shares files.
- Decisions D1–D9 (PLAN §1): online shared vLLM for training, small eval store, 5 arms, 1 epoch, window-mean
  condition; the 24K comparison against the existing arms.
- **GPU partition (user):** 1 GPU vLLM shared by the 5 long-horizon trainers, 5 GPUs for those trainers, 2 GPUs for the
  24K comparison (GPUs 0, 1). The 24K arms are tested under exactly their training conditions.
- **Track B code:** `online.summary_features` (new, default None = unchanged behaviour). A features file
  (`generator/summary_features.py`, keyed by sha256 of the prompt token ids) replaces the last-token summary for
  every row: train, validation, test and OOD. Nothing falls back silently:
  - no summary extraction is queued;
  - `_accept` records no last-token vector;
  - the persistent and legacy summary caches are keyed by the features identity;
  - a missing prompt raises `KeyError`;
  - the generator input width comes from the file;
  - training writes `summary_features.json` next to `checkpoint.pt`, and `offline_eval._load_trained` refuses to
    evaluate a run with different features, or with features it was not trained with.
  - Tests: `tests/unit/generator/test_summary_features.py` (4 pass, including a full tiny campaign on features with no
    prompt requests).
- Features (`scripts/dflash_port/feat24k/build_features.py`) over 51,410 distinct prompts (subsets 0–7 of n0001-102k
  + OOD v4):
  - `tmean`: fp32 mean of the stored bf16 states over all prompt tokens, layers 2–34, 20,480 dims. Rows not in the
    24K store are skipped.
  - `ultrabert150m`: decoded prompt text, mean over non-special tokens, layers 12/18/24, 2,304 dims.
  - No normalisation, as for B0's raw states.
- Recipes `examples/dflash-lora/feat24k/generator_r64_24k_{tmean,ub150}.yaml`: B0's recipe plus `summary_features`
  only. Matrices `matrices/feat24k_{tmean,ub150}.yaml`. Launcher `scripts/dflash_port/feat24k/run.sh` (lanes on GPUs
  0 / 1 start when their features file exists; HF private).
- Features built: `tmean` 27,410 prompts (24,000 of the 51,410 not in the 24K store; 308 s), `ultrabert150m` 51,410
  prompts (810 s). Generator regression with the change: 580 passed, 10 skipped (`logs/regression_featB.log`).
- 12:02 / 12:13 UTC: both lanes failed at W&B init (no API key on this box; logs kept as `*_nowandb_fail.log`).
  12:19 UTC: relaunched with the user's key passed through the environment only (not written to disk).

### 2026-12-04: Track A decisions (user)

- P ∈ {256, 512, 1024, 2048}, equal rows per P; P = 0 is evaluated with the c = 0 adapter kept (PLAN D10).
- Refresh eval: recompute first, stale K/V second (D11). Implementation by virtual rows (D12).

### 2026-12-04: Track A code (worktree `../lhtrain-wt`, branch `lhtrain-dev`, merged into main)

- 12:23 UTC: my edit of `online_activations.py` / `campaign_train.py` broke the first B1/B2 relaunch at start (lanes import
  the live tree). Since then Track A code is developed in a git worktree and merged only after tests.
- W&B 401 on the second relaunch: the pasted key was cut one character short; 12:28 relaunch with the full key (env only).
- **Window mean** (`online.summary_pool: window_mean`, `summary_window: 1024`): fp32 mean of layers 2–34 over the
  1,024 positions before the boundary. Recorded as `summary_pool.json` next to a run; evaluation refuses a mismatch.
  Stored last-token summary entries are never used with another pool.
- **Cut-point release** `t0001-cut-v1` (`scripts/dflash_port/lhtrain/build_cut_release.py`, local only): 101,200 rows,
  exactly 25,300 per P; 466.7M tokens to extract per epoch (783M for whole rows), 81.0M supervised. Overlap check in
  NEWMIX format: 1,200 evaluated rows vs 100,000 train rows by id, prompt hash and full-token hash: 0.
- **Anchors** (`block_drafter.anchor_basis: supervised`): the density counts loss-span tokens, so a 36K-context row with
  a 256-token span gets 16 anchors, not 2,250. The default (`packed`) is left out of the drafter identity.
- **No up-front summaries** (`online.summaries_upfront: false`): the prompt-summary pass would extract prompt + c for
  every row (almost a second pass); inputs are pooled from each row's own full extraction instead.
- Recipes `examples/dflash-lora/lhtrain/`: thinking training / trajectory recipes (40,960 context, token budget, responses),
  A1–A5 and smoke recipes. Dry runs resolve.
- **Refresh eval** `scripts/dflash_port/lhtrain/refresh_eval.py` (fork, commit 3acf5e7): base drafter identical block
  for block to `drift.py` on 20 test rows; recompute and stale modes; ~55 rows/min/GPU at P=1024 (≈ 40 GPU-min per arm
  for 2,210 rows). Target runs in-process, so **the 0.74 TB eval store (D9) is not needed** and was not built.
  bf16 kernel tiling flips 0–1.7 % of blocks between segmentations (±0.01–0.02 τ per row).
- Regression: 582 passed, 10 skipped; `test_activation_cache::evicts_lru` fails 2 of 3 times on main too (mtime LRU
  under load), unrelated.
- Extractor (`scripts/dflash_port/lhtrain/extractor.sh`, GPU 7, port 8000, `/dev/shm/lhtrain-online`): up 13:56 UTC
  (`--max-model-len 40961` was refused; 40,960 is the model maximum).
- 13:57 UTC: smoke, A1–A5 × 40 updates on GPUs 2–6 sharing the one extractor.
- **Smoke result** (13:57–14:23 UTC, A1–A5 × 40 updates, one extractor): all five trained, validated and saved;
  window-mean arms wrote `summary_pool.json`; `/dev/shm/lhtrain-online` empty afterwards (no leaked files).
  - GPU memory ≈ 25 GB per trainer at 40,960-token microbatches.
  - Compute ≈ 1 s/update (drafter forward + backward ≈ 0.8–0.9 s); the rest is data wait on the shared extractor.
    40 updates took 353–398 s (≈ 9–10 s/update, falling to 4.6–5.4 s by updates 30–40).
  - Validation (600 held-out cut rows) ≈ 7–10 min with all five validating at once.
  - Projection for 1 epoch: ≈ 14 h training + ≈ 2 h validation (12 passes) per arm, all five in parallel.
    Data-bound: a second extractor would roughly halve it but takes a trainer GPU (user split: 1 vLLM + 5 trainers).
- **14:23 UTC: A1–A5 launched** (`scripts/dflash_port/lhtrain/train.sh`, GPUs 2–6, extractor GPU 7, W&B on, key from the
  environment only; logs `output/dflash-lora/lhtrain/logs/train/`; runs `/workspace/yusuf/runs/dflash/think100k/`).
- **14:47 UTC (user): A4/A5 stopped** (≈ 25 min in, < 50 updates) to un-load the shared extractor; partial dirs renamed
  `*.killed-20261204-shared-extractor`. They restart from zero, **each with its own extractor**
  (`scripts/dflash_port/lhtrain/big_arm.sh`; recipes now use ports 8001 / 8002, `/dev/shm/lhtrain-online-a4|a5`,
  provenance `vllm-provenance-a4|a5`). Same data order, draws, seed and schedule; only timing differs.
  - A4: server GPU 5, trainer GPU 6, started 14:48 (GPUs freed by the stop; no need to wait).
  - A5: server GPU 0, trainer GPU 1, queued until the 24K lanes print `FEAT24K LANES DONE` and GPUs 0–1 are empty.
  - A1–A3 keep the shared extractor on GPU 7 (now 3 trainers instead of 5).
- **15:55 UTC: FEAT24K done** (B1 / B2 trained and evaluated). Report `reporting/dflash/FEAT24K.md`: B1 and B2 match B0
  on validation / test / OOD v4 (all Δ vs B0 within ±0.015 τ, CIs include 0); both beat static and AMB on val/test.
  Reading controls (domain-mean ΔW, GENDIAG) pending a free GPU. A5 started on GPUs 0/1 (server 0, trainer 1).
- 16:01 UTC: A5 extractor up (GPU 0, port 8002); A5 trainer GPU 1, W&B e298813d4c8d9e5e; ≈ 3.2 s/update.
- FEAT24K push to HF (private) had failed: today's new config fields changed the run-record digest of every earlier
  run. Fix (`run_arm.configuration_digests`): a record written before a field existed still matches while that field
  holds its default. Pushes re-run.
- 16:19 UTC: reference refresh evals (`eval_refs.sh`) co-located on trainer GPUs 2–4 (their trainers wait on the shared
  extractor; GPU util 0–4 % before): base (P=0), static r64 102K (P=0), AMB r64 102K (P 0–2048); test then OOD v4.
- `eval_arms.sh` queued: each arm is evaluated on the GPUs it frees as soon as it is DONE (recompute P 0–2048, then
  stale at P=1024; static P=0); when A1–A3 are all done the shared extractor stops and GPU 7 runs the FEAT24K reading
  controls (B1, B2).
- **FEAT24K HF push: blocked.** After the digest fix, `push_matrix.py --visibility private` reached HF and got
  `403 Forbidden: You don't have the rights to create a model under the namespace "erdem-erdem"` (the cached HF login on
  this box is not erdem-erdem's). Passing the user's token through the environment was refused by the session's
  permission check, so the pushes wait for the user. Runs are complete locally:
  `/workspace/yusuf/runs/dflash/newmix24k/newmix24k-generator-attn-r64-3ep-kl-pt256-{tmean,ub150}`.
  Command, once allowed: `HF_TOKEN=… .venv/bin/python scripts/dflash_port/push_matrix.py
  examples/dflash-lora/matrices/feat24k_{tmean,ub150}.yaml --visibility private`.
- Reference evals (thinking test, 600 rows, recompute, P=0): base τ 3.649; static r64 102K τ 4.225.
- **17:06 UTC: reference evals done** (`output/dflash-lora/lhtrain/eval/{base,static102k,amb102k}/summary.json`).
  τ overall and by answer position (1,024-token bins; recompute):

  | Drafter | split | τ | 0K | 2K | 4K | 8K | 12K | 16K | 24K |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|
  | base | test | 3.649 | 3.62 | 4.49 | 4.24 | 3.61 | 3.02 | 2.68 | 2.45 |
  | static r64 102K | test | 4.225 | 3.76 | 4.71 | 4.74 | 4.40 | 3.95 | 3.54 | 3.28 |
  | AMB r64 102K, P=0 | test | 4.266 | 3.73 | 4.69 | 4.74 | 4.46 | 4.09 | 3.71 | 3.44 |
  | AMB r64 102K, P=256 / 1024 / 2048 | test | 4.260 / 4.261 / 4.259 | | | | | | | |
  | base | OOD v4 | 3.966 | 3.70 | 4.97 | 4.68 | 3.73 | 2.97 | 2.81 | 3.22 |
  | static r64 102K | OOD v4 | 4.416 | 3.87 | 5.20 | 5.17 | 4.54 | 3.72 | 3.55 | 3.90 |
  | AMB r64 102K, P=0 | OOD v4 | 4.391 | 3.84 | 5.14 | 5.10 | 4.51 | 3.80 | 3.67 | 3.94 |
  | AMB r64 102K, P=256 / 1024 / 2048 | OOD v4 | 4.410 / 4.405 / 4.400 | | | | | | | |

  Reading: all drafters drift (peak at 2–4K, then falling; base loses ~45 % of its τ by 24K). Refreshing the existing
  AMB (trained only at c = 0 on no-think data) changes τ by ≤ 0.02 at any P: zero-shot refresh does nothing. The
  Track A arms test whether a model trained for refresh does better.
- 17:55 UTC: `scripts/dflash_port/lhtrain/analysis.py` (cells × P, AUG(T) vs base at 4/8/16/32K pooled and fixed-row,
  paired stratified bootstrap) → `output/dflash-lora/lhtrain/analysis/analysis.json`. On the references (500
  resamples): AMB-102K refresh − P=0 on **test**: Δτ −0.004 to −0.007, all CIs include 0; on **OOD v4**: +0.019
  [+0.011, +0.027] at P=256, shrinking to +0.010 [+0.001, +0.018] at P=2048 (fixed-row AUG 16K, 67 rows: +0.028
  [+0.014, +0.044] at P=256). The earlier note "zero-shot refresh does nothing" holds on test but not exactly on OOD:
  a small positive effect there. AUG 32K CIs are wide (few rows past 16K: test 104 rows ≥ 16K).
  Progress at 17:49: A1 1,420 / A2 1,500 / A3 1,480 / A4 1,790 / A5 1,170 of 5,556; ETA A4/A5 ≈ 00:00, A1–A3 ≈ 03:00 UTC.
- **2026-12-04 23:57 UTC: A4 DONE** (5,556 updates), its extractor stopped; eval on GPUs 6 (test) + 5 (OOD) from 23:59.
  **2026-12-05 00:24 UTC: A5 DONE**, eval on GPUs 1 (test) + 0 (OOD).
- **A4 first results (recompute; 500 resamples; `analysis.py`)**, thinking test (600 rows) / OOD v4 (1,010):

  | Cell | test τ | OOD τ | test AUG 8K / 16K / 32K vs base |
  |---|---:|---:|---|
  | base | 3.649 | 3.966 | 0 |
  | static r64 102K | 4.225 | 4.416 | +0.43 / +0.67 / +0.81 |
  | AMB r64 102K, P=0 | 4.266 | 4.391 | +0.42 / +0.71 / +0.90 |
  | A4 big window, P=0 | 5.217 | 5.098 | +0.96 / +1.67 / +2.57 |
  | A4 big window, P=256 | 5.885 | 5.687 | +1.16 / +2.19 / +4.59 |
  | A4 big window, P=2048 | 5.877 | 5.667 | +1.15 / +2.19 / +4.58 |

  A4 P=256 − P=0: test +0.667 [+0.541, +0.803], OOD +0.589 [+0.454, +0.737]. P=256 vs 2048: ≤ 0.02 apart.
  τ(t) on test, A4 P=256: 4.15 (0K) → 5.45 (4K) → 5.92 (8K) → 7.07 (16K) → 9.61 (24K); base 3.62 → 4.24 → 3.61 →
  2.68 → 2.45. The drift is gone and τ rises with position (later bins have few rows: 103 at 16K, 37 at 24K).
  **Open, needs A2 (static, same data):** almost no dependence on P (256 ≈ 2048) means the gain over P=0 may come from
  any in-answer condition (c = 0 is rare in training: P / answer length), not from tracking the content; and the rise
  with position may come from long-context thinking training itself (late thinking text is often repetitive), which A2
  also gets. A2 − A4 at each P separates these.
- 2026-12-05 00:35 UTC: A4 eval done (incl. stale at P=1024: test −0.027 [−0.031, −0.023] vs recompute, OOD −0.006
  [−0.025, +0.029]: keeping stale K/V costs little). GPUs 5 + 6 freed: the **FEAT24K reading controls** (tmean,
  ub150) started there at 00:36 instead of waiting for GPU 7 (`logs/eval/controls_*_early.log`; `eval_arms.sh` will
  re-run them on GPU 7 at the end with identical outputs unless stopped).
- 00:43 UTC: **source controls** (`refresh_eval.py --source once|xrow`, `eval_sources.sh`) for A4 (GPU 2) and A5
  (GPU 3), test + OOD: `once` = a single refresh at c = P (256, 1024), held; `xrow` = every adapter generated from the
  previous row's conditions (P 0, 256). Purpose: A4's gain over P = 0 barely depends on P, so is it row-specific
  content (xrow ≪ own), or any in-answer condition (once ≈ own)? Smoke on 3 rows ran. `analysis.py` reports them.
- **01:01 UTC: A5 eval done.** OOD source controls moved to the freed GPUs 0 (A4) and 1 (A5)
  (`eval_sources_one.sh`; `eval_sources.sh` stopped after launching the test xrow runs, which continue on GPUs 2/3).
  Test (600 rows), recompute; Δ with 95 % CI (500 resamples):

  | Cell | A4 big window τ | A5 big last τ |
  |---|---:|---:|
  | P=0 | 5.217 | 5.565 |
  | P=256 / 1024 / 2048 | 5.885 / 5.881 / 5.877 | 5.881 / 5.880 / 5.878 |
  | stale, P=1024 | 5.855 | 5.867 |
  | once at c=256 / c=1024 | 5.531 / 5.674 | 5.654 / 5.778 |

  - A5 P=256 − P=0: +0.316 [+0.259, +0.376] (OOD +0.268). A4 − A5 at P=0: −0.347 (the window-mean c=0 condition
    is a prompt-end window, weaker than the last-token one); at P ≥ 256: +0.004 [−0.011, +0.031] (OOD −0.017
    [−0.039, −0.002]): with refresh the two conditions converge.
  - once < periodic for both arms (A4 once@256 − P=256: −0.353 [−0.432, −0.288]; once@1024 − P=1024: −0.207): the
    gain needs refreshes through the answer, not one in-answer adapter. Yet P=256 ≈ P=2048. Candidate reading: the
    generator's adapter depends on the position input (boundary b) or on slowly changing content; holding an early
    adapter for 20K tokens loses. xrow (other row's condition at a similar boundary) separates content from position.
  - Stale K/V: A5 −0.013 [−0.017, −0.010] test, −0.003 OOD.
- 01:02 UTC: **FEAT24K reading controls done** (GPUs 5/6, 14 min each). Centroid (domain-mean ΔW) − own: B0 −0.001
  [−0.008, +0.006], B1 tmean −0.012 [−0.020, −0.004], B2 UltraBERT −0.008 [−0.015, −0.001]: prompt-wide inputs give a
  small non-zero per-row part, B0 none. Added to `reporting/dflash/FEAT24K.md`. `eval_arms.sh`'s GPU-7 controls step
  will redo them at the end (same outputs); I stop it then.
- 01:10 UTC: `eval_arms.sh` stopped (A4/A5 parts done; it would have run A1–A3 test → OOD serially and repeated the
  FEAT24K controls). Replaced by `eval_final.sh`: per A1–A3 arm, test and OOD in parallel (A2: GPUs 3 + 5; A1: 2 + 6;
  A3: 4 + 0), A1/A3 also stale at 1024 and the once/xrow source controls; stops the shared extractor after
  "TRAIN LANES DONE". Log `logs/eval_final.log`.
- 01:07 UTC: **xrow on test** (adapters from the previous row's conditions, same category, at its matching boundary;
  1,000 resamples):

  | Δτ (test) | A4 big window | A5 big last |
  |---|---|---|
  | xrow − own, P=0 | −0.015 [−0.036, +0.009] | −0.015 [−0.036, +0.010] |
  | xrow − own, P=256 | −0.126 [−0.169, −0.089] | −0.079 [−0.120, −0.045] |
  | xrow P=256 − own P=0 | +0.542 [+0.443, +0.648] | +0.237 [+0.193, +0.286] |
  | own P=256 − own P=0 | +0.667 [+0.541, +0.803] | +0.316 [+0.259, +0.376] |

  Reading: at the prompt (P=0) the row's own condition is worth ≈ 0.015 (a same-category donor does almost as
  well: the domain-router picture of NEWMIX). Inside the answer, the row's own content is worth 0.08–0.13 τ, and about
  80 % of the refresh gain (A4 0.54 of 0.67, A5 0.24 of 0.32) survives with another row's content at a similar
  position. Candidate reading: most of the gain is position/phase-dependent (a generic "deep in a thinking answer"
  adapter, plus the length input), a smaller part row-specific. Caveat: the donor is the neighbouring row of the
  same category in id order, its boundary differs (its own prompt length + c), and once/xrow were run on one seed.
- 01:20 UTC: A4/A5 OOD once/xrow done; same picture as test (OOD xrow − own at P=256: A4 −0.126 [−0.176, −0.094],
  A5 −0.093 [−0.148, −0.057]; once@256 − P=256: A4 −0.303, A5 −0.188).
- 01:22 UTC: **pos / cond controls** (`refresh_eval.py --source pos|cond`, P=256) for A4 and A5, test + OOD, on the
  idle GPUs 1/6 (A4) and 5/0 (A5) before A1–A3's evals need them. `pos` = refresh only the length input (condition
  from the prompt end, boundary prompt+c); `cond` = refresh only the condition (boundary fixed at the prompt length).
  Separates the generator's two inputs as the source of the refresh gain.
  A1–A3 at 01:20: 4,600 / 5,000 / 4,920 of 5,556 (ETA ≈ 03:35 / 02:30 / 02:45 UTC).
- 01:46 UTC: **pos / cond done (test + OOD).** The length input carries none of the refresh gain:
  pos (length refreshed, condition from the prompt) − P=0: A4 +0.000 [−0.001, +0.002], A5 +0.001 (test; OOD the same);
  cond (condition refreshed, length fixed) − P=256: A4 +0.001 [−0.001, +0.002], A5 +0.001. **The whole gain comes from
  the refreshed condition.** With xrow (≈ 80 % survives another row's condition at a similar position) and once
  (holding one in-answer condition loses 0.1–0.35): the condition mostly carries where the answer is in its
  progression (generic for its category and phase), and ≈ 20 % row-specific content.
- **02:43 UTC: A2 DONE**, eval done 02:50 (test GPU 3, OOD GPU 5). **A2 static (same thinking cut-point data) τ test
  5.666, OOD 5.522** (static 102K no-think: 4.225 / 4.416). τ(t) test: 3.95 (0K) → 5.28 (4K) → 5.73 (8K) → 6.76
  (16K) → 9.10 (24K). **The static adapter trained on long thinking data removes the drift by itself.** The long-context
  rise is a property of the training data / context length, not of the generator.
  Generators vs A2 (test; OOD in brackets):
  - P=0: A5 −0.101 [−0.163, −0.045] (OOD −0.086), A4 −0.449 (−0.424). Without refresh the prompt-end adapter is
    worse than the static one: AUG 32K −0.74 (A5): the gap grows with position.
  - P=256: A5 +0.215 [+0.181, +0.264] (OOD +0.182 [+0.161, +0.211]); A4 +0.219 [+0.173, +0.289] (OOD +0.165
    [+0.153, +0.177]). With refresh the generator beats the static adapter by ≈ 0.2 τ on both splits.
- 02:52 UTC A3 DONE; **03:10 UTC A1 DONE, TRAIN LANES DONE**, shared extractor stopped. 03:58 UTC **all evals done**
  (`eval_final.sh`). A1/A3 P=256: test 5.794 / 5.791, OOD 5.617 / 5.615; vs A2 +0.128 / +0.125 (test). Big generator
  − AMB at P=256: +0.09 (both conditions, both splits).
- **Report: `reporting/dflash/LHTRAIN.md`** (all cells, curves, contrasts, controls, limitations). Analysis with 2,000
  resamples in `output/dflash-lora/lhtrain/analysis/analysis.json`. All 8 GPUs are idle as of 04:00 UTC; no further
  runs are queued (follow-ups need the user's choice).
