# AMB full-data online run — progress

Goal (user 2026-11-28): train the AMB core generator (r64) on the full ~1.2M-row 6-domain release with activations
extracted **online** by a running vLLM verifier (no activation store). First question from the user: *can we train
our generators online at all, and is it equivalent to the offline (store) path?* This file records that check.
The full PLAN / launcher work is not started (user: no long run now).

## 2026-11-28 — online ≡ offline check (short smokes)

What was never exercised before: every training so far used `online.activation_store.mode: read`, which never
contacts vLLM (`OnlineActivations.check_server` returns early). Store fills used the same `OnlineActivations` class
and the same extractor flags, so extraction itself was known; the training loop pulling from vLLM was not.

Setup (all evidence under `/workspace/yusuf/runs/amb_full/`):
- Extractor: GPU 1, `launch_vllm.py train models/qwen3-8b --target-layer-ids 2 10 18 26 34 --include-last-layer
  --hidden-states-backend file --hidden-states-path /tmp/speculators-dflash-online-amb-full --strict-provenance
  --provenance-dir /workspace/yusuf/runs/amb_full/smoke_online/provenance/vllm -- <same vLLM flags as the NEWMIX 24K
  store fill>` (verified identical to `activation-store-newmix24k/provenance/vllm/vllm_command.txt` apart from the
  relative model path). Log `smoke_online/extractor.log`. Ready ≈ 9 min after start (cold).
- Online smoke: `examples/dflash-lora/amb_full/smoke_online_amb_r64.yaml` = `newmix/smoke_amb_r64_24k.yaml` with
  `online.activation_store: null` (60 updates, validation 0/30/60 on the 600 NEWMIX validation rows, same seed and
  rows). `run_arm.py ... --tier amb-full-smoke --mode train --no-wandb --no-hub --output-root
  /workspace/yusuf/runs/amb_full`, GPU 0. Completed.
- Noise floor: `examples/dflash-lora/amb_full/smoke_offline_rerun_amb_r64.yaml` (byte copy of the offline smoke, new
  name), store read, GPU 0.
- Comparison: `scripts/dflash_port/amb_full/compare_smoke.py OFFLINE_DIR ONLINE_DIR` (validation per subset +
  every checkpoint tensor); `scripts/dflash_port/amb_full/compare_extraction.py 64 OUT` (read-only: 32 validation +
  32 train rows re-extracted through the running vLLM, compared with the 24K store).

Results:
| check | result |
|---|---|
| offline 11-21 vs offline rerun | **bit-identical**: 298/298 checkpoint tensors (incl. RNG), every validation score — the offline trainer is deterministic |
| validation online vs offline, update 0 / 30 / 60 | 0.444684 / 0.444858 / 0.448755 vs 0.444689 / 0.444844 / 0.448739 (Δ −5e-6 / +1.4e-5 / +1.6e-5; max per-subset Δ 5e-4) |
| checkpoint online vs offline | 80/298 tensors identical; model weights median rel diff 7.7e-4, max 1.6e-2 on `core_b` (zero-init B, still tiny after 60 updates) |
| fresh vLLM extraction vs 24K store | 63/64 rows bit-identical; the one differing row is short (172 tokens), rel max 8.9e-4, mean-abs rel 1.5 % |
| training time, 60 updates | online 245 s vs offline 215 s (+14 %); data wait per update ≈ equal (0.6–2.3 s both) |
| validation time, update 0 (600 rows, cold) | online 172 s vs offline 158 s |

Reading: generator training runs online end to end (vLLM serves, rows are extracted, cached, trained on, validated,
checkpointed). It is equivalent to the store path up to bf16 batch variance in extraction: a row extracted in a
different batch composition can differ by ≤ ~1e-3 relative (known since NEWMIX 2026-11-20,
`dflash_port/newmix/PROGRESS.md` "Online ≡ offline check"; mostly short rows). Since the offline trainer itself is
bit-deterministic, all online-vs-offline differences come from this extraction effect; it moves validation by
≤ 2e-5 after 60 updates. Online runs are therefore not bit-reproducible run to run (batch composition depends on
request timing) — record this as a property of online runs.

Not yet checked: throughput at scale (this smoke reads 24K-pool rows with a 120 GiB RAM cache; RSS reached 97 GiB in
60 updates as the cache filled), resume after killing the trainer / extractor mid-run, W&B / HF, long-run stability.

## 2026-11-28 (later) — user: generate all responses, train 3 epochs on 1.2M online, unattended

Plan and decisions: `PLAN.md`. Launcher: `scripts/dflash_port/amb_full/run.sh` (one command, resumes every phase).

- **Responses did not exist** beyond n0001-102k (107,100 rows): the HF dataset `dyn-spec-train-1.4M-decontaminated`
  holds user turns only (checked `messages` roles); trajectories-v2 on HF holds only `releases/n0001-102k`.
- **Credentials:** the W&B key and HF token the user pasted equal the ones already in `~/.netrc` /
  `~/.cache/huggingface/token` (compared without printing); nothing new written. Both verified (W&B viewer, HF
  `erdem-erdem`).
- **Selection `n0002-full`** (`build_full_release.py select`, 4 min): 1,195,092 train + 5,100 held-out rows;
  1,198 subsets (math 296, code 235, science 175, chat 198, roleplay 160, formal 134); train ∩ held-out: 0 ids,
  0 identical `messages`; **all 107,100 n0001 rows identical** (subset, membership, prompt tokens, max_tokens).
- **Reusing the 102K responses is safe:** same model files, same vLLM (0.31.0 then and now), same decoding
  (`sample`, seed 0 per request), same prompt tokens and caps (checked row by row); a regeneration would differ only
  by bf16 batch effects, as any two generations do. Seeded 107,100 responses (`seed`; n0001's dir also held answers to
  its discarded first held-out draw, filtered out). **To generate: 1,093,092** (math 278,907, code 217,029,
  chat 180,446, science 157,008, roleplay 143,000, formal 116,702).
- **Package + loader test** (`pkgtest`: n0001 rows packaged by the new code, subset 16 cut to 500 train / 0 held-out):
  packaged parquet **byte-identical** to n0001 (4 files checked); 1 min 48 s for 104K rows (full ≈ 20 min).
- **Launcher smoke findings (each fixed, then re-smoked):**
  1. loader: the trajectory recipe's `hub` block must equal the training recipe's → per-release copies of both.
  2. loader + campaign required 1,000 train + 50 held-out rows in every subset → a release may now declare
     `expected_counts` per subset (package does it for the irregular ones); undeclared releases are
     checked as before. Tests: `test_local_input_{rejects_undeclared,accepts_declared}_irregular_subset`.
     CPU load of the test release: 103,800 rows in 17 s, 3.5 GiB.
  3. the launcher would retry a deterministic error 30 times → stops after 3 failures without a new checkpoint.
  4. the trainer's periodic Hub backup fails for DFlash (`serving/bundle.py`: serving export not implemented) →
     trainer runs `--no-hub`; `hub_sync.py` uploads checkpoint + provenance + GENDIAG to the private repo
     (`training-snapshot/`) every 5,000 updates; final publish `push_matrix.py --visibility private`.
- **Measured in smoke v2 (store-fill extractor flags 0.40 / 128 seqs, client 128 / 256 / lookahead 2):**
  prompt summaries chat 14 s, code 22 s, formal 54 s per 1,000-row subset (extractor GPU mostly idle, trainer
  process ~500 % CPU: client-bound) → full release ≈ 7 h once (cached on disk afterwards); updates 10–30:
  wall 3.6–4.4 s, data wait 1.1–1.6 s (early updates also pay kernel compilation: drafter fwd 540 → 1,446 ms).
  Update-0 validation completed (162 s, 600 rows); W&B logging live; GENDIAG `diag.jsonl` + snapshots written.
- Online settings and extractor flags are **not part of the run identity** (checked `resolved_experiment.json`), so
  they can be tuned on resume. Smoke v3 uses: client concurrency 256, buffered 512, lookahead 8; extractor
  0.85 GPU memory, 256 seqs, 16,384 batched tokens.
- Unit tests: generator suite 568 passed / 13 skipped (before the loader edit); after it, related files
  (`test_online_campaign`, `test_structure_study`, `test_epoch_training`, `test_validation_sampling`): 44 passed.
- **Smoke v3 (tuned settings, `SMOKE=1 run.sh`, release n0002-pkgtest, 120 updates) — passed:**
  - validation 0.444684 (update 0; = this morning's online value, offline/base 0.444689) → 0.448786 (60) →
    0.449716 (120); test eval 0.44042; W&B run `dflash-smoke-amb-full-launcher-*` live;
  - timings (updates 10–120, log every 10): mean wall **3.62 s**, data wait **1.17 s** vs 4.04 / 1.50 s with the
    store-fill settings (v2, updates 10–40) → −10 %; drafter fwd/bwd ≈ 0.5–0.6 / 0.45–0.55 s once compiled;
  - GENDIAG probe 1.1–1.9 s per diagnostic step (every 250 in the full run ≈ 17 min total); `diag.jsonl` and
    snapshots written;
  - **extractor kill test:** vLLM killed (SIGKILL) at 11:34 during the update-120 validation; the validation
    finished from the RAM cache, the test eval failed on connection errors at 11:36:59, the launcher stopped the
    extractor, restarted it (ready 11:48:41), reran the matrix (train skipped as completed) and finished the test
    eval at 11:55:51 — no manual step;
  - hub_sync: snapshots at updates 0 / 40 / 80 / 120 uploaded to the private smoke repo (`training-snapshot/`);
  - final private publish: failed first (`push_run` expected an activation store) → fixed for online runs
    (publishes the extractor provenance); rerun: 49 files, 224 MB, repo private, includes train_command.txt,
    speculators.patch, provenance/vllm (vllm_command.txt, checkpoint_sha256.txt).
- **Trainer kill → resume test** (fresh 60-update run, checkpoint every 20, transient files in /dev/shm):
  `kill -9` at update ≈ 30 (12:21:25); rerun loaded the cached summaries (29 s), resumed from update 20, the same
  W&B run ("Resuming run dflash-smoke-amb-full-resume-gseed42"), checkpoint at 40, finished 60 (exit 0).
  A completed run is skipped, not extended ("Skipping completed matching experiment").
- `/dev/shm` instead of `/tmp` for transient hidden-state files: data wait 1.7–2.4 s (no better; the client in the
  trainer process is the limit, not the disk) → kept `/tmp` (no 32 GB tmpfs limit).
- **Package speed-up:** responses loaded once instead of once per category (test release 108 → 54 s; parquet still
  byte-identical to n0001).
- **Full dry-run** (`write_recipes.py full` + `run_arm.py --dry-run`): unresolved [], 199,182 updates, 1,198 train
  subsets; resolved config vs AMB 24K differs only in name/repo, online block, updates, validation interval, hub
  interval, pool, provenance path; training/trajectory recipes differ only in `hub.release`.
- **Full run started 12:34:48** (`setsid nohup scripts/dflash_port/amb_full/run.sh`, log
  `/workspace/yusuf/runs/amb_full/full/launcher.log`). Responses: 2 shards × 546,546 rows; first 2,000-row chunk
  ≈ 290 s per GPU (n0001's first chunks were 5.3 min and it averaged 10.75 rows/s per GPU) → expected ≈ 14 h,
  worst ≈ 22 h. Then package → recipes → extractor → summaries (≈ 7 h) → training.
- **Online client speed-up (before training starts):** CPU profile of the per-row work on a 1,450-token, 6-layer
  bf16 file (68 MB): `load(path.read_bytes())` 18 rows = 2.97 s serial / 1.96 s with 8 threads (read 1.22 s +
  decode 1.74 s; GIL-bound) — this is the ≈ 1.2 s data wait seen in the smokes. Memory-mapped `load_file` + one
  `clone()` per tensor: **0.44 s** serial, bit-identical tensors. Applied in `online_activations._generate` (file
  still removed after the copy); `test_online_campaign` + `test_activation_store`: 28 passed. Also speeds up the
  prompt-summary phase (same path). The full run's training process starts after packaging, so it uses this code.

## 2026-11-29 — responses done, training started

- **Responses:** both shards `SHARD DONE` (12:35 → ≈ 03:07, ≈ 14.5 h, no retry); 1,200,192 response lines.
- **Package** 03:07–03:16: release `n0002-full` = 1,200,192 rows (math 296,757, code 234,879, science 174,858,
  chat 198,296, roleplay 160,850, formal 134,552, incl. the 5,100 held-out); 30,950 answers hit the length cap
  (2.6 %; n0001 2.4 %). `datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0002-full/release_stats.json`.
- 03:18 recipes + private HF repo `erdem-erdem/dyn-spec-dflash-newmixfull-amb-attn-r64-3ep-kl-pt256`; hub_sync
  started; 03:20–03:29 extractor (GPU 1); **03:29 matrix attempt 1** (train on GPU 0, GENDIAG every 250).
- Data load ≈ 7 min (RSS 27 GiB). Prompt summaries started 03:36: chat ≈ 13.5 s per 1,000 rows (as in the smoke;
  the mmap change does not move short-prompt summaries) → ≈ 7 h, training expected ≈ 10:30–11:00 UTC.
- **Prompt summaries done 08:35** (17,984 s ≈ 5.0 h, faster than the 7 h estimate). **Training running since ≈ 08:35:**
  - update-0 validation **0.444684** (= the online/base value of the smokes; 600 rows, 124 s);
  - updates 40–110: wall 2.56–3.28 s, data wait 0.63–1.44 s (smoke v3 before the mmap fix: 3.62 / 1.17 s mean);
    trainer ETA at update 110: **177 h (≈ 7.4 days → ≈ 2026-12-06 10:00 UTC)**, plus eval/test/OOD/analyses;
  - memory: trainer RSS ≈ 245 GiB = activation cache at its 120 GiB cap + ≈ 98 GB prompt-summary vectors
    (1.2M × 20,480 fp32) + data; cgroup anon 265 GiB of 512 (watched; alert at 420);
  - W&B run `dflash-newmixfull-amb-attn-r64-3ep-kl-pt256-gseed42` (id 74951b22e5d1ea86, project dyn-spec-dflash-v1);
    GENDIAG `diag.jsonl` writing; hub_sync waiting for update 5,000.
- **Update 5,000 at 12:32** (13,781 s of training → **2.76 s/update**; trainer ETA 152 h → ≈ 2026-12-05 21:00 UTC).
  Validation (600 rows, pooled full_acc): 0.44468 (0) → **0.45592 (2,500) → 0.45808 (5,000)**; per domain at
  5,000: chat 0.283, code 0.572, formal 0.524, math 0.686, roleplay 0.220, science 0.463 (all above update 0).
  Same updates in AMB 100K: 0.45612 / 0.45762 (best 0.46136 at 15,500); AMB 24K: 0.4559 at 2,500 (best 0.45709).
  hub_sync: snapshots at update 0 (08:49) and 5,000 (12:34:57) in the private repo. cgroup anon stable ≈ 268 GiB.

## 2026-12-05 — run complete, evaluation, comparison, page

- **No restarts.** Host up since 2026-11-16, one launcher process (pid 639018, started 2026-11-28 12:34), one matrix
  attempt (2026-11-29 03:29), 0 `matrix failed`, no `resuming from` in any log.
- **Training done 07:40** (update 199,182; 495,011 s of updates = 137.5 h, of which 36.2 h data wait; elapsed
  531,586 s). Final validation full_acc 0.4697 (best 0.4699 at 185K). The final hub_sync snapshot was 07:23. Eval
  re-run 0.4698, test 0.4610, OOD v4 0.4919 (full_acc). Private publish 07:41–07:48 (53 files, 1.39 GB, revision
  14baf99).
- **Analyses failed (non-fatal):** `gendiag/common.py` hard-coded `store_mode="read"`, and run_arm refuses that when
  there is no store. Fix: read mode only when the recipe has `online.activation_store`; online runs use the live
  extractor. `run.sh` got `ANALYSES_ONLY=1` (preflight → controls → posthoc with the extractor; skips analyses
  already done). Rerun started 08:31.
- **τ comparison** (`compare_arms.py --reference amb100k_r64 --resamples 10000`, val / test / OOD) vs AMB r64,
  AMB r512 and static r64 100K: `output/dflash-lora/amb_full/compare_vs_100k.md`. Test τ 6.362 vs 6.218 (+0.144
  [+0.126, +0.162]); OOD 6.504 vs 6.418 (+0.086 [+0.067, +0.106]); validation 6.481 vs 6.331. All domains improve
  on test; formal +0.401, code +0.229.
- **Equal-update check:** validation 0.4598 vs 0.4600 (100K run) at 10K updates. The gain comes from training past
  the 100K run's 17K updates on fresh rows.
- Report `reporting/dflash/AMB_FULL.md`; page https://claude.ai/artifact/A7aV5hxkKEBDPXFZoohQv2 (source
  `reporting/dflash/pages/amb_full/`, `scripts/dflash_port/amb_full/build_page.py`).
- **Analyses done** (`ANALYSES_ONLY=1 run.sh`, extractor 08:33–08:42, controls 08:42–09:02, posthoc 09:02–09:16;
  GPUs free after 09:16). Reading controls: domain-mean ΔW −0.025 [−0.034, −0.016] vs own (100K: −0.005 n.s.);
  same-domain swap −0.049 (100K −0.015). Posthoc: ρ o_proj 0.68 (100K 0.50), PR 2.05 (1.39), same-domain
  objective gap 0.0012 (0.0005); straight-path τ shares static 54 % / trunk 44 % / writing −7 % / reading 8 %.
  Records copied to `dflash_port/amb_full/analysis_{controls,posthoc}.json`. Uploaded to the private HF repo under
  `analysis/` (GENDIAG diag.jsonl, controls, posthoc, comparison; commit 34db82e). Report and page updated.
