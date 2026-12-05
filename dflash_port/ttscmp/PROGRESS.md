# TTSCMP PROGRESS

- 2026-12-05 05:20 UTC: LHTRAIN page published: https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z
  (`reporting/dflash/pages/lhtrain/`, `scripts/dflash_port/lhtrain/build_page.py`).
- 05:30 UTC: examined the drift page and TTS (PLAN §1–2). TTS repo cloned read-only to
  `/workspace/yusuf/dyn-spec/external/tts/{repo,paper.pdf}` (not run). Nemotron pilot prompts: 2,393 / 2,393 in the
  Track A train set. Drift-page OOD answers ≠ release OOD answers (same prompts, 16 / 1,010 identical answers).
- 05:24 UTC: P1 started: `scripts/dflash_port/ttscmp/eval_drift_rows.sh` (8 models × lhnewmix/lhood, recompute, P 0/256,
  8 GPUs). Logs in `output/dflash-lora/ttscmp/logs/`.
- 05:35–06:05 UTC: **first-hand reading** of the TTS paper (all 31 pages) and the repo. Earlier, the repo was read
  mostly through a subagent. Findings now confirmed in the code:
  - The bs = 1 protocol that produced Table 1 is full-weight, S = 1, lr 1e-5, loss `lk`.
    - Sources: `run_bs1.py` defaults, `README.md`, server defaults in `DFLASH_TTS_DESIGN.md`.
    - The paper's Algorithm 1 says KL + λ KL(q_t‖q) and LK only for EAGLE-3. We follow the code (PLAN §2.3).
  - Loss details (`dflash_tts.py` `compute_loss`):
    - Draft positions 1..15 pair with target verify rows 0..14 of the **drafted** block.
    - Weights exp(−k/7), normalised; no acceptance mask; fp32 softmaxes.
  - Update (`_backward_and_step`): backward, then fp32 masters, `clip_grad_norm_(1.0)`, `torch.optim.Adam(lr)`,
    write back to bf16. `fc` and `hidden_norm` get no gradient.
  - Lifecycle: context K/V are stale (appended before the update of the round); reset at every prefill.
  - Batched LoRA runs use `kl` with λ 0.9, where `kl` = λ KL(p‖q) + (1−λ) CE(q, argmax q).
  - `--speculative-accept-log-dir` plus `examples/tts/accept_length_curve.py` give AL by output length. Their tests
    hold an independent float64 DFlash block forward (`reference_forward`), usable as our oracle.
- 06:05 UTC: **PLAN rewritten around reuse:**
  - Their server unchanged: live ground truth, V1, Fig. 5 on our hardware.
  - Their loss vendored.
  - Their tests and reference as oracles (V0, V2–V4).
  - Our harness calibrated against live accept logs (V6/V7).
  - Detailed TODO.
- 05:40–06:05 UTC: P2 install of their fork into `external/tts/venv`:
  - The first try failed: the `sglang-grpc` Rust extension needs a Rust compiler.
  - The failed build left `python/build` and `python/sglang.egg-info` in the clone. Both are git-ignored, created by
    me, and removed; the clone is clean (`git status` empty).
  - Second try: a `git archive` copy (`external/tts/build_src`) with only the Rust ext stanza removed
    (`external/tts/logs/build_src_pyproject.diff`). That extension serves only `--grpc-mode`.
- 06:10 UTC: P2 install done.
  - A second blocker: unpinned `kernels` resolved to 0.19.1, which rejects transformers 5.6's `LayerRepository(...)`
    at import. Fixed with `kernels==0.12.3`, which also needs a repo-side note.
  - The venv now imports `sglang 0.5.12+tts` (torch 2.11.0+cu130).
  - Install logs: `external/tts/logs/install{,2,3}.log`.
- 06:20 UTC: **V0 passed.** All of the authors' TTS unit tests pass in our install:

  | Test | Passed |
  |---|---|
  | `test_tts_loss` | 15 / 15 |
  | `test_dflash_tts` | 158 / 158 |
  | `test_dflash_block_forward` | 124 / 124 |

  Logs are in `output/dflash-lora/ttscmp/tests/`. `-I` must not be used: the tests import a sibling module.
- 06:25 UTC: P4 code written:
  - `scripts/dflash_port/ttscmp/tts_vendor.py`: vendored from bee77c8 with the Apache-2.0 notice.
    - `lk_per_position` verbatim.
    - `compute_loss` (tp = 1 branch), `position_weights`.
    - `TTSUpdater`: fp32 masters, `clip_grad_norm_`, `torch.optim.Adam`, write-back, reset; their
      `_backward_and_step` made synchronous.
  - `scripts/dflash_port/ttscmp/tts_harness.py`:
    - `ContextCache` (stale, per layer), `block_hidden` (follows `DFlashBlockForward.block_hidden`).
    - Serving walk, grid τ + walk AL.
    - Outputs in the `refresh_eval.py` record format; `merge` reused.
- 06:30 UTC: **V2–V4 passed** (`scripts/dflash_port/ttscmp/tests/test_parity.py`, run in the authors' venv):
  - V2: the vendored loss equals `DFlashTTSState.compute_loss`, bit-equal in value and gradient, for lk and kl.
  - V3: `block_hidden` + `ContextCache` vs the authors' float64 `reference_forward` (copied; their test #1 ties it to
    `DFlashBlockForward`):
    - forward: max rel 4.8e-7;
    - gradients of all block weights: max rel 1.9e-6;
    - cache K/V: max rel 2e-7;
    - no gradient to fc / hidden_norm.
  - V4: five `TTSUpdater` steps equal five `DFlashTTSState.step` calls on a bf16 toy drafter with fp32 masters:
    weights **bit-equal after every step**. lr = 0 leaves the weights bit-equal, and reset restores them bit-exactly.
- 06:35 UTC: cost profile on the real drafter (965 M trainable parameters; H100):
  - The forward with a 16K cache is ≈ 6 ms (CPU-launch bound).
  - The forward + backward is ≈ 15 ms.
  - The step costs ≈ 35 ms: foreach Adam ≈ 25 ms (the authors' optimizer; fused would be 12 ms, but we keep theirs),
    gradient cast 6 ms, clip 5 ms, write-back 2 ms.
  - So ≈ 55 ms per round.
  - Answer tokens: drift-page rows 10.5 M, thinking test 5.1 M, OOD 4.3 M. That gives ≈ 40 GPU-h for the drift-page
    rows and ≈ 38 for test + OOD, less as TTS raises τ.
- 05:51 UTC: **P1 done** ("DRIFT ROWS DONE"). It took 27 minutes on 8 GPUs; base on lhood took 278 s for 1,010 rows.
- 06:45 UTC: **P1 check passed.**
  - The drift page's curves (`data.drift.curves`, built by `longhorizon/drift.py summarize`) are **reasoning-only**:
    blocks with pos + 16 ≤ think_end.
  - Against those, P1's base `reasoning` curves are identical: same rows in every bin, max |Δτ| ≤ 0.001 (rounding)
    for newmix/all and ood/all.
  - The `all` curves (answers included) differ by design.
  - **Rule for the page: every model is drawn from its `reasoning` curves.**
  - Pooled τ on the 2,210 drift-page rows (one seed):

    | Model | P | NEWMIX (reasoning) | OOD (reasoning) | NEWMIX (all) | OOD (all) |
    |---|---|---:|---:|---:|---:|
    | base | 0 | 3.854 | 3.839 | 3.973 | 4.011 |
    | static102k | 0 | 4.392 | 4.354 | 4.537 | 4.524 |
    | amb102k | 0 / 256 | 4.418 / 4.406 | 4.336 / 4.359 | 4.563 / 4.552 | 4.505 / 4.531 |
    | A2 static | 0 | 5.322 | 5.701 | 5.462 | 5.828 |
    | A1 AMB window | 0 / 256 | 4.977 / 5.394 | 5.043 / 5.779 | 5.088 / 5.528 | 5.186 / 5.903 |
    | A3 AMB last | 0 / 256 | 5.270 / 5.404 | 5.547 / 5.783 | 5.386 / 5.538 | 5.675 / 5.907 |
    | A4 big window | 0 / 256 | 5.001 / 5.490 | 5.084 / 5.856 | 5.115 / 5.616 | 5.234 / 5.979 |
    | A5 big last | 0 / 256 | 5.283 / 5.490 | 5.498 / 5.843 | 5.391 / 5.617 | 5.631 / 5.969 |

  - The order is the same as LHTRAIN's: refreshed generators at P = 256 are above A2 static, which is above the
    102K-trained adapters, which are above base.
- 06:50 UTC: **V5 (lr = 0 on 20 short lhood rows)** comes close but misses my criterion:
  - Grid τ 4.6052 vs base 4.6136, i.e. mean Δ −0.0084 per block over 1,915 blocks; 12 of 20 rows differ.
  - Walk AL is 3.555 against a grid τ of 4.605. Serving anchors land right after a rejected (harder) token, so walk AL
    is lower; V6 calibrates it against live.
  - Diagnosis on the worst row (Δ −12, one anchor at τ 3 vs 14):
    - It already shows with a one-shot cache, so the incremental appends are not the cause.
    - The flip is at a slot where the reference's top-two bf16 logits are **exactly tied** (gap 0.0).
    - Hidden states differ by ≤ 0.6 on |h| ≈ 80, one bf16 ulp: cuDNN SDPA vs FlexAttention, and different GEMM tilings.
  - The logic itself is exact (V3/V4), and lr = 0 leaves the weights bit-equal.
  - Open: is the bias one-sided? A forward-only check on 300 rows (with a CI) is running.
  - Either way, the TTS effect is reported against the harness's own lr = 0 / frozen walk as well as against base.
- 06:50 UTC: lazy finite check:
  - The update no longer syncs the host each round. The flag accumulates on the GPU and is read at the row end.
  - Any non-finite update makes the row be re-walked with the authors' eager check.
  - The parity tests keep the eager default.
- 06:55 UTC: P3 preparation:
  - Their prompts are rendered with `render_prompts.py` into `output/dflash-lora/ttscmp/live/prompts`.
  - **GPQA◇ is gated** for the cached HF login: skipped, and the token was not touched.
  - z-lab drafter downloaded at revision 9b41424b to `external/tts/models/`. Its SHA-256 c7028780… equals our local
    copy's.
  - `live/run_live.py`: their `run_bs1.main()` unchanged, plus the answers (output ids and prompt ids) for the harness
    re-walk.
  - `live/drive.py`: a GPU pool, one (arm, benchmark) per server, accept logs per arm, provenance.
  - Harness additions: `ExactVerifier` (the target on the drafted block over the answer's KV, as their verify) and a
    `live:<run_dir>:<arm>` row source.
  - The live smoke (AIME25, 2 prompts, 4K cap, both arms, GPUs 1 and 2) started at 06:27.
- 06:30 UTC: **V5 forward-only check (300 lhood rows, 35,693 anchors), harness vs `score_anchors`:**
  - 98.73 % of anchors are equal; flips go both ways (234 up, 218 down).
  - Mean Δτ is +0.00025, 95 % CI [−0.0028, +0.0032]. **No bias**, so the 20-row −0.008 was noise from bf16 tie flips.
  - The incremental cache is not bit-equal to a one-shot cache (0/30 rows). That is expected from different GEMM
    shapes, and it causes no bias.
  - V5 is passed on this criterion.
- 06:34 UTC: drift page republished with the trained drafters (version 1796452451-c4b5).
- 06:36 UTC: **live smoke 1 (06:27; AIME25, 2 prompts, 4K cap):**
  - Baseline works: AL 3.875 on prompt 0. Results, answers (`outputs/*.jsonl`) and accept logs are written.
  - **The TTS arm failed:** "DFlash TTS enabled (full-weight) … trainable_params=1048626432" appeared, then the
    warm-up update ran out of memory ("Tried to allocate 96 MiB … 5 MiB free"). After 3 failed updates TTS disabled
    itself, and then the scheduler ran out of memory.
    - run_bs1 uses `--mem-fraction-static 0.75`, which leaves ~5 GB on an 80 GB card. The TTS state needs about
      1.05 B × (4 B fp32 master + 8 B Adam + 4 B grad) ≈ 17 GB.
    - The KV pool was 278K tokens; a request needs ≤ 33K.
  - **Accept logs went into their build copy:** `--speculative-accept-log-dir` was relative, and the server runs with
    cwd = their repository.
  - Fixes in `drive.py`:
    - `--mem-fraction 0.55` (passed through to run_bs1's own flag, the same for both arms).
    - `--out` and `--prompts` resolved to absolute paths.
    - The first smoke's accept logs were moved to `smoke/accept_run1`. They are one integer per round (= their format).
  - Smoke 2 (both arms at 0.55; the baseline also checks that the pool size does not change answers) started at 06:37.
- 06:52 UTC: **live smoke 2 passed** (AIME25, first 2 prompts, 4K cap, both arms at `--mem-fraction 0.55`):

  | arm | prompt 0 AL | prompt 1 AL | tok/s |
  |---|---|---|---|
  | baseline | 3.875 | 3.690 | 104 / 100 |
  | tts_s1 | 4.112 | 4.016 | 21 / 23 |

  - The baseline answers are **bit-identical** to smoke 1's (at 0.75), with the same AL. So the pool size does not
    change outputs (`--enable-deterministic-inference`, as in run_bs1).
  - TTS server log:
    - "DFlash TTS enabled (full-weight) … loss=lk lr=1.00e-05 freq=1 gamma=7.00 grad_clip=1.00 async=True
      trainable_params=1048626432".
    - Per request: "rounds=996 updates=995" and "rounds=1020 updates=1019". Every round updates except the last, as
      in the code.
    - max_abs_weight_change reaches 3.9e-3.
  - On these two prompts TTS gains +6 % and +9 % in AL at 4K tokens. The paper's AIME25 figure is 3.1 → 4.2 at 32K.
  - Accept logs (`accept/<arm>/<rid>.txt`) and answers (`outputs/*.jsonl`, prompt_ids_match = True) are written.
  - **TTS serving is 5× slower here** (≈ 190 ms per round against ≈ 40). The harness profile was ≈ 55 ms for a
    forward + backward + step. The cause is not investigated: it is a throughput matter, and the comparison is in AL.
- 06:55 UTC: **deviation from the paper's protocol (cost): live on the first 8 prompts per benchmark, not 32.**
  - At 21 tok/s, 32 prompts × up to 32K tokens is ≈ 14 GPU-h per TTS benchmark.
  - 8 prompts × 7 benchmarks × 2 arms ≈ 27 GPU-h on GPUs 0–2.
  - `drive.py --gpus 0,1,2 --arms tts_s1,baseline --num-prompts 8 --out output/dflash-lora/ttscmp/live/runs_n8`
    (log `logs/live_n8.log`). GPQA◇ is gated, so it is skipped.
- 06:50 UTC: **P6 started** (`run_harness.sh`, GPUs 3–7, one process per GPU; splits lhnewmix → lhood → test).
  - A first launch with two processes per GPU ran out of memory: each process reaches ~42 GB on long rows. It was
    stopped and its partial output deleted.
- 07:05 UTC: **P6 early check** (first 20 lhnewmix rows, chat category, 400–5,400 tokens):
  - Harness TTS grid τ against the base P1 rows (same ids): pooled 3.017 vs 2.937, so +0.08.
  - The gain grows with length: +0.19 to +0.24 on the rows over 2.6K tokens, and ≈ 0 on short rows.
  - The direction and growth match the paper.
  - No non-finite updates. About 25–70 s per row.
- **~07:53 UTC: the machine rebooted.** Live (P3) and harness (P6) died; nothing lost (all source committed at 07:00;
  live keeps answers per request, the harness saves every 5 rows). `git` was gone after the reboot (reinstalled
  with apt). At the reboot: live 27/32 AIME answers, harness 245/1,200 lhnewmix rows.
- 08:30 UTC: **resume with a deadline** (user: everything ends in 10–11 h; plan B; PLAN §9). Queue left ≈ 140 GPU-h
  vs ≈ 84 available → OOD v4 release dropped, fused Adam, balanced shards, lhood cut at the stop (18:15 UTC).
- 08:35 UTC: code for the resume:
  - `tts_vendor.TTSConfig.fused_adam` (default False = theirs).
  - `tts_harness.py`: `--fused-adam`; `--balance` (longest-first by answer tokens, skipping rows in
    `shard_prior.json`, fixed pseudo-random order within a shard); `--stop-at`; `prior` (consolidates earlier
    shards); each row records its optimizer.
  - `run_harness.sh`: `SHARDS` subset. `live/calib.py` for P5.
- 08:36 UTC: **V4f (optimizer level) passed** (`output/dflash-lora/ttscmp/tests/parity_v4f.log`; V0–V4 re-run, all pass):
  identical gradient sequences, 50 steps: masters within 2.5e-6 (lr 3e-3) / 3.7e-4 (lr 1e-5) of the largest update,
  ≤ 0.056 % / 0.001 % of bf16 elements differ. A first, stricter version (20-step toy trajectory against their state,
  ≤ 1 ulp) failed with 87 % of elements differing: on the 30K-parameter toy at lr 3e-3, gradients depend on the
  weights and single-ulp differences compound. That is a trajectory property, not an optimizer difference; it is
  kept as a note in the test docstring.
- 08:36 UTC: lhnewmix's 245 rows → `shard_prior.json` (old partials kept as `.old_partial_shard*.json`). Balanced
  split of the remaining 955 rows: 6 × 0.892M tokens; 955 + 245 = 1,200, no duplicates.
- 08:37 UTC: live resumed on GPUs 0–1 (`drive.py`, same out dir; finished requests are skipped).
- 08:40 UTC: smoke of `--balance --stop-at` (stop after 4 min): stops cleanly, writes `shard5.json` with
  `stopped_early`. Harness shards 1–5 launched on GPUs 3–7 (`--fused-adam --balance --stop-at 18:15 UTC`,
  splits lhnewmix → test → lhood).
- 08:48 UTC: **V4f-e2e passed**: fused vs foreach on 12 finished lhnewmix rows (same ids; `tests/v4f_e2e_fused_12rows.json`):
  pooled grid τ 2.2726 vs 2.2752, row Δ mean −0.003 (sd 0.012), 7/12 rows identical; TTS − base on these short rows
  +0.036. The difference is bf16-noise sized (V5) and an order below the effect. The first rows of a process are
  slow (≈ 190 ms per round, compilation for new shapes) and settle at ≈ 60 ms. Shard 0 launched on GPU 2.
- 09:05 UTC: `scripts/dflash_port/ttscmp/analysis.py` (P7): every split restricted to the rows TTS holds (paired),
  bootstrap and AUG from `lhtrain/analysis.py`, TTS − base by answer length, **capped vs finished rows**, every split
  also as `<split>/finished` (answers that ended below the 32K cap), live table paired by prompt.
  Dry run on the 245 earlier lhnewmix rows (provisional, ~20 % of the split):
  - All rows: TTS τ 4.73 vs base 3.58. 2 capped rows (4,096 of 45,946 blocks) have TTS τ 12.5 vs base 4.45:
    a capped answer is usually a repetition loop, which TTS learns within the answer. They dominate late bins/AUG.
  - Finished rows (243): TTS − base +0.475 [+0.33, +0.67]; A2 static − TTS +0.205 [+0.17, +0.25];
    A3/A1 P256 − TTS +0.26; A4/A5 P256 − TTS +0.32 [+0.27, +0.37]; amb102k P256 − TTS −0.18.
  - TTS − base grows with length: +0.05 (< 2K), +0.10 (2–4K), +0.41 (4–8K), +1.35 (8–16K).
  - Live, paired prompts: AIME24 2.84 → 4.27 (+50 %, n 6), AIME25 3.41 → 4.37 (+28 %, n 6); paper AIME25 3.1 → 4.2.
- 09:00 UTC: P5 prepared. `live/p5.sh` waits for "LIVE DONE", then on GPUs 0–1: V6 (baseline answers, frozen walk,
  exact verify), V7 (TTS answers, TTS updates with the authors' foreach Adam, exact verify), V7b (TTS answers, ref
  targets); AIME24, AIME25, math500_hard; stop 18:15 UTC; then `live/calib.py` per arm. Started (waiting).
  - Fixes on the way: the live split path is `runs_n8/qwen3-8b_dflash` (the first smoke found 0 rows);
    `variant_name` now names frozen exact runs `tts-frozen-exact`; `--categories` filter.
  - `calib.py` measures AL, the equal prefix, and agreement at **shared anchors** (the walks re-align whenever both
    start a round at the same answer position).
  - **Smoke (1 live baseline answer, AIME25 #5, 4,988 tokens, GPU 7 beside a shard):** walk AL 5.1636 vs live
    5.1636 (Δ 0.02 %); the first round difference comes at 5 % of the rounds, then the walks re-align: 94.2 % of live
    rounds start at a position the harness also uses, and 95.8 % of those have the same τ. Meets the V6 criterion
    on this row.
  - `analysis.py` gets the live AL-by-output-length curves (their Fig. 5) through the authors'
    `accept_length_curve.binned_accept_length` (imported from the clone). Current AIME data, 2K bins:
    baseline 3.64, 3.91, 3.65, 3.03, 2.72, 2.54 … 1.89 at 20K; TTS 3.81, 4.22, 4.36, 4.12, 4.02, 4.37 … 3.83–5.16
    past 18K (≤ 4 requests).
- 09:20 UTC: **throughput check: fused Adam gives no speed-up.** 68 rows since the resume (warm-up rows left out):
  61.5 ms per round on rows < 4K (foreach before: 61.9), 90.9 vs 88.8 on 4–12K; 41 vs 41 tok/s per GPU. The PLAN §9
  estimate (+25–30 %) came from the isolated step profile; in the walk the step is memory-bound (~50 GB of
  traffic per round over 965M parameters: grad cast, clip, Adam, write-back), and fused Adam moves the same bytes.
- 09:22 UTC: tried **two processes per GPU** with the target offloaded to pinned CPU memory between prefills
  (`--offload-target`, per-GPU prefill lock; peak 51.8 GB on one GPU): each process ran at half speed (121–132 ms per
  round on 3–5K rows vs ≈ 62 alone), so no gain. nvidia-smi utilization (6–68 %) understates how busy the GPU is.
  `--offload-target` stays in the code (unused).
- 09:22 UTC: harness stopped for the change; 90 rows (fused Adam) added to `shard_prior.json` (now 335 rows;
  `prior` merges into an existing prior, old files kept as `.old_prior_0.json`, `.old1_*`). Per-row partial saves.
- 09:32 UTC: **relaunched as a shared work queue** (`--queue q3`: every worker walks the split in the fixed
  SHA-1 order and claims rows with an O_EXCL file; any number of workers can join): 6 workers on GPUs 2–7,
  **back to the authors' foreach Adam** (no reason left for the deviation; 90 rows keep `optimizer` = fused).
  P5 trimmed to AIME24/25; afterwards GPUs 0–1 join the queue as workers 6/7 (`p5.sh`, restarted).
  **Projection at 41 tok/s per GPU:** lhnewmix complete ≈ 15:00 UTC; test ≈ 55–65 % of its rows (a pseudo-random,
  unbiased subset; comparisons are paired); lhood none. Deadline kept (18:15 stop).
- 10:15 UTC: queue check: 61 rows in 43 min, no duplicates, no overlap with the prior (claims = done + in progress).
  The pooled rate looked low (32 tok/s per GPU), but per row in processing order it is **warm-up**: each worker's
  first 4–6 rows run at 100–160 ms per round (compilation for new shapes), then 54–65 ms on 1K rows and 80–90 on
  12K, as before the restarts. Every restart costs ≈ 20–30 min per worker, so no more restarts. (py-spy cannot attach
  here: ptrace is not permitted in the container; its wheel stays in the scratchpad.) Projection unchanged:
  lhnewmix ≈ 15:30 UTC, test ≈ 55–60 % at the stop.
