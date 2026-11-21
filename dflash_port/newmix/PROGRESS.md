# NEWMIX progress (living log; newest last)

## 2026-11-20

- **Request** (see PLAN.md): delete the Nemotron 100K store; fill 24K and 100K stores from the new dataset with equal
  rows per domain; push to HF; then wait for training go.
- **How the old stores were built (read):** rows come from trajectory releases (`azeeer/eagle3-qwen3-8b-trajectories-v1`,
  release `r0002-100k`; local mirror `datasets/eagle3-qwen3-8b-trajectories-v1`): per category `data.json` (manifest:
  subsets of 1,000 train + 100 validation rows, pinned revisions) and `<cat>-NNNNN/{train,validation}.parquet` with
  `input_ids` = chat-templated prompt + Qwen3-8B response (ends with `<|im_end|>`), `loss_mask` on the response.
  r0001/r0002 sampling: T 0.7, top-p 0.8, top-k 20, seed 0, max 4,096 tokens, prompt truncated at 4,096, thinking off.
  The store fill (`scripts/dflash_port/fill_store.sh`) resolves a recipe, starts the vLLM extractor and extracts the
  recipe's train rows and stored eval rows. The 4 categories were hard-coded (`DOMAINS`, bank `Literal`).
- **Deleted** `output/dflash-lora/activation-store-mix100k` (6.3 TB, 101,000 rows + OOD v3; never pushed to HF, so
  the deletion is final). Kept its `fills/`, `provenance/`, `extractor.json`, `identity.json` in
  `output/dflash-lora/deleted-store-records/activation-store-mix100k/` (15 KB) so the MIX100K runs stay traceable.
- **Code (uncommitted, tests pending):** `CampaignConfig.categories` (default: the 4 Nemotron categories; must be
  unique and include `math`) replaces `DOMAINS` in `campaign_inputs`, `local_campaign`, `structure_study`,
  `validation_sampling`, `campaign.job_config`; bank `Dataset.category` also accepts `science`, `roleplay`, `formal`.
  Lint: no new findings.
- **User (interrupting):** choose decoding from a check: greedy on 1,000 diverse prompts; greedy if the model does not
  loop, temperature sampling if it does. Document everything in plan / progress / todo files. → This folder created.
- **Decoding check started** (10:59 container time): `scripts/dflash_port/newmix/decoding_check.{py,sh}`. 1,000 prompts
  sampled (seed 20261120) from the store candidate pool (per domain the first 17,000 train rows by `sample_order`;
  formal equal thirds): chat/code/formal/math 167, roleplay/science 166; all sub-domains present. Greedy on GPU 0,
  r0001 sampling on GPU 1, same prompts. Output `output/dflash-lora/newmix/decoding-check/`.
  **Decision rule fixed before the results:** greedy if its loop rate (hit the token cap inside a verbatim cycle) is
  ≤ 1 % overall and ≤ 3 % in every category; otherwise sampling.
- **Release membership built** (`scripts/dflash_port/newmix/build_release.py select --release n0001-102k`):
  6 categories × 17 subsets × (1,000 train + 50 held-out) = 102,000 train + 5,100 held-out rows. Held-out rows of
  subsets 1 and 3 come from the dataset's test split, the rest from its validation split. Formal: SQL 5,667 /
  Lean 5,667 / TikZ 5,666 train. Evaluation sets will be subsets {0, 2} (validation, 100 / category) and {1, 3}
  (test, 100 / category). Validation part per subset is 50 (`expected_validation_examples: 50`) to avoid generating
  unused held-out responses.
- **Regression suite** for the `categories` refactor running in the background (`/workspace/yusuf/runs/newmix/t1_categories.log`).
- **Decoding check result → sampling** (`DECODING_CHECK.md`): greedy loops 2.2 % (math 6.6 %, formal 4.2 %; Lean 11.8 %,
  geometry 12.2 %) vs sampling 0.7 %; greedy fails the pre-set rule. Stores use the r0001 sampling (T 0.7, top-p 0.8,
  top-k 20, seed 0). Each arm took ≈ 2 min per 1,000 prompts on one H100 → full release ≈ 2 h on two GPUs.
- **Responses started** for `n0001-102k` (107,100 prompts), 2 shards (GPU 0: rows with even index, GPU 1: odd),
  `scripts/dflash_port/newmix/generate_responses.sh`; logs `/workspace/yusuf/runs/newmix/responses_s{0,1}.log`;
  resumable per 2,000-row chunk.
- **Regression suite** (categories refactor; `/workspace/yusuf/runs/newmix/t1_categories.log`): 1,075 passed / 10 skipped
  / 8 failed = the 5 known `modal` failures + 3 in `test_validation_sampling.py` (its config stub has no
  `categories`). Fixed with a fallback to the 4 Nemotron categories; those 3 pass, related structure / pool tests pass.
- **More code:** `structure_study.SUBSET_NAME` accepts the new category names; `make_eval_splits.py --trajectories ROOT`
  (default unchanged) and per-category counts derived from the subset names.
- **Recipes** `examples/dflash-lora/newmix/`: `trajectory_recipe.yaml`, `training_recipe.yaml` (mix24k KL + D-PACE with
  the new dataset / release; arm ranks set later), `store_24k.yaml`, `store_100k.yaml` (fill only; pools of 4 and 17
  subsets per category; eval subsets {0,2} / {1,3}; `categories`, `expected_validation_examples: 50`). The trajectory
  revision is a placeholder until the release is pushed to `erdem-erdem/dyn-spec-qwen3-8b-trajectories-v2`.
- **Responses:** first 2,000-row chunks in ≈ 5.3 min per GPU; ETA ≈ 2.3 h (≈ 12:45 container time).
- **Evaluation discussion (user):** asked what was evaluated before. Findings: EAGLE-3 serving suite
  (`examples/eagle3-lora/benchmark_suite.yaml`): Nemotron math / code / stem / chat + `RedHatAI/speculator_benchmarks`
  HumanEval, math_reasoning, summarization, 50 prompts each, 256 tokens, C1/2/4/8, GuideLLM. DFlash offline: Nemotron
  stored rows (M0 200; math10k / MIX24K / MIX100K 500 + 500) and OOD v2 / v3 (same three benchmarks, 50 / 80 each,
  256-token answers; v3 truncates 72 / 80 HumanEval and 34 / 80 math answers). GSM8K only appears as a data-generation
  config, never as an eval. RedHat suite has 8 files (HumanEval 164; math_reasoning, qa, question = MT-Bench, rag,
  summarization, translation 80 each; tool_call 200).
- **Decisions (user):** in-distribution 100 + 100 per domain, stratified by sub-domain, plus a saved 200 + 200 version;
  OOD = new **OOD v4**: SpecBench-style 6 × 80 + HumanEval, GSM8K, MATH-500, MBPP, LiveCodeBench 100 each + AIME25
  (only 30 exist), answers capped at 1,024 tokens. Details in PLAN.md "Evaluation".
- **Selection v2 (stratified held-out):** `build_release.py select` rewritten for the held-out part: stratified by
  sub-domain (seeded shuffle inside each sub-domain, round-robin over sub-domains); test-split rows in subsets
  1, 3, 5, 7, validation-split rows in 0, 2, 4, 6, 8–16. Main eval = {0,2} / {1,3}; extended = {0,2,4,6} / {1,3,5,7}.
  Train rows unchanged (ids and order verified identical to v1, `selection_v1.parquet`); responses are keyed by row id,
  so v1 answers are reused; 3,502 new held-out rows get answers (top-up run). Example: math main val / test =
  12–13 rows of each of its 8 sub-domains; chat 11–12 of each of 9.
- **Responses (main run) done** 11:40: both shards (107,100 rows, v1 selection), 83 min.
- **OOD v4 prompts** (`scripts/dflash_port/newmix/build_ood_v4.py select`, output `output/dflash-lora/ood-v4.pending/`):
  1,010 prompts (MT-Bench, translation, summarization, qa, math_reasoning, rag 80 each; HumanEval, GSM8K, MATH-500,
  MBPP, LiveCodeBench v6 100 each; AIME25 30). LiveCodeBench uses its own prompt wording; MBPP prompt + asserts.
  **Contamination check vs all 1,195,092 train prompts** (MATH-500 / AIME25 / MBPP / LCB were not in the curation's
  decontamination). Iterations, kept for the record:
  1. any shared word 13-gram → AIME25 only 20 / 30 clean: all hits were answer-format boilerplate ("where m and n
     are relatively prime positive integers. Find m+n", in up to 790 train prompts);
  2. ignoring grams in ≥ 5 train prompts → still generic task phrasing (LCB 109 of 175 hit: "You are given a
     sequence A = (A_1, …)"), but MATH-500 showed real near-copies;
  3. **final rule:** a shared 13-gram of the benchmark's own problem text (no template wrapper) makes a train prompt a
     candidate; contaminated if ≥ 0.4 of the OOD prompt's word 5-grams occur in that one train prompt. Threshold set
     by reading all 73 pairs ≥ 0.2: ≥ 0.4 are copies (e.g. "What is the range of y = log2(√sin x) …" verbatim),
     MATH-500 problems quoted inside Lean tasks, or NuminaMath synthetic rewrites of the same MATH problem with other
     numbers; below 0.4 mostly boilerplate (AIME 11 / 27 at 0.35 / 0.30).
  Result: 6 MATH-500 prompts replaced; every other benchmark clean (max containment of a selected prompt: MATH-500
  0.39, AIME25 0.35, HumanEval 0.29, LCB 0.17, others 0). Note: MATH-500 is the least "out of distribution" set:
  62 of its 500 problems have a ≥ 0.2 pair in our math train data (NuminaMath synthetic_math rewrites MATH problems).
- **Running:** held-out top-up (GPU 0), OOD v4 answers (GPU 1, 1,024-token cap).
- **Top-up done** (3,502 held-out rows, 6 min). **OOD v4 answers done** (1,010 rows; 73 at the 1,024 cap: AIME25 28 / 30,
  MATH-500 23 / 100, LCB 8, MT-Bench 5, MBPP 4, rag 3, qa 1, HumanEval 1).
- **Release packaged** (`build_release.py package`): `datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0001-102k`,
  6 × 17,850 rows, 124 M tokens (supervised 95.6 M), 2,542 answers (2.4 %) at the 4,096 cap; 0.22 GB parquet.
  Per category tokens: math 26.5 M, formal 31.2 M, science 18.6 M, code 17.0 M, chat 16.5 M, roleplay 14.5 M.
- **Eval split files** (`make_eval_splits.py --trajectories …`): `eval_splits.json` (100 + 100 / category) and
  `eval_splits_200.json` (200 + 200); 0 excluded candidates, 0 overlap with the 102,000 train rows.
- **HF (private):** trajectories `erdem-erdem/dyn-spec-qwen3-8b-trajectories-v2` @ a19cde439d0421ff9de5526778b9c3c4b6bb4736
  (release + card + vLLM provenance of the 3 generation servers + selections + eval split files); OOD v4
  `erdem-erdem/dyn-spec-dflash-ood-v4` @ a2d39632250b6ba1aa30b25513632b6528269783 (with provenance). Recipes pinned
  to the trajectory SHA.
- **Recipes resolved (dry):** store_24k 25,200 rows (4,200 / category), store_24k_ext 26,400, store_100k 103,200,
  store_100k_ext 104,400; OOD v4 attaches 12 subsets / 1,010 rows. `EVALUATION.md` written.
- **Fills started 11:59** (`scripts/dflash_port/newmix/fill_stores.sh`): 24K on GPU 0 (port 8000), 100K on GPU 1
  (port 8001); extended recipe (covers main) with the 32-row online ≡ offline check, then OOD v4. Logs
  `/workspace/yusuf/runs/newmix/fill_{24k,100k}.log`. Note: both extractors started in the same second and share
  one server log name (`output/dflash-lora/logs/extractor-20261120T115913Z.log`); provenance dirs are per store.
- **Fill progress 12:29:** extraction began ≈ 12:07 (extractor startup incl. strict-provenance checkpoint hashing ≈ 8 min).
  24K: 16,512 / 26,400 rows (1.0 TB); 100K: 12,800 / 104,400 rows; ≈ 61 MB per row → 100K store ≈ 6.4 TB (33 TB free).
  ETA 24K ≈ 12:45 (+ OOD v4), 100K ≈ 15:00.
- **24K store filled 12:53** (`output/dflash-lora/activation-store-newmix24k`): 26,400 rows (24,000 train + 1,200 + 1,200
  extended eval rows) = 52,800 entries (prompt summary + full), + OOD v4 1,010 rows (2,020 entries); no pending files.
  Fill records `fills/20261120T120802Z.json`, `fills/20261120T125332Z.json`.
- **Online ≡ offline check: not bit-identical this time** (full hidden states max |diff| 26.0, summary 4.0, tokens
  identical; earlier stores: full 0.0). Investigated with `scripts/dflash_port/newmix/compare_detail.{py,sh}` (own
  extractor, provenance outside the store; same extractor settings verified), 32 rows (the check's first 16 + 16 from
  the middle), record `fills/compare_detail-20261120T131332Z.json`:
  - stored vs fresh extraction **run concurrently (as in the fill): bit-identical on all 32 rows, every layer**;
  - stored vs fresh extraction **one row alone**: 28 / 32 identical; the 4 others equal exactly the alone-vs-batched
    difference; extracting a row alone twice is identical (deterministic);
  - the 4 rows are the only very short sequences (119–147 tokens); alone, vLLM runs them with a different GEMM shape
    than in a batch (bf16 batch-variance). Size: per-layer max relative |diff| ≤ 1.8e-3 (layer 36), mean |diff| ≈
    1.4–2 % of mean |h| on those rows, growing with depth (layer 2: 0.06 abs; layer 36: 26 abs).
  - Why earlier stores showed 0.0: Nemotron rows have long answers, so the check's first 32 rows had no such short
    sequence. **Conclusion:** the store is correct and internally consistent; training and offline eval read only the
    store. No action; noted as an extraction property (sequence-length / batch dependent bf16 numerics).
- **24K store push started 13:15** (private, `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix24k`, nice / ionice so
  the 100K fill keeps priority); log `/workspace/yusuf/runs/newmix/push_store_24k.log`.
- **Brainstorm (user): config, eval readiness, estimates.** Facts gathered: Nemotron configs (MIX24K r32 static /
  1.1B per-module generator; ABL24K 2 ep sweep; MIX100K static r512 / generator r64 shared heads 0.45B; all KL +
  D-PACE, lr 1e-4, 18 rows / update). Timings from run records (`/workspace/yusuf/runs/dflash/*/run_record_*.json`):
  ABL24K 2,667 updates 107–129 min; MIX24K 4,000 updates static 172 / generator 183 min; MIX100K 16,667 updates
  static 716 / generator 752 min; evals (500 rows) val 7–8 min, test 2.1–2.3 min, OOD v3 1.2–1.4 min. Eval system:
  offline modes exist and read the store; OOD v4 attaches; gaps: 4 hard-coded categories in `compare_arms.py` /
  `summarize_runs.py`, no eval-rows override, no DFlash serving benchmark.
- **Decisions (user):** rank 64 both arms (generator = MIX100K design); comparability by config match + old Nemotron
  checkpoints on the new sets; prepare eval system now and run base evals on GPU 0. → PLAN.md "Phase 2".
- **24K store push** still uploading (first waiter fired on a false log match; re-armed on `hub.json`).
- **Eval tooling (phase 2):**
  - `compare_arms.py` / `summarize_runs.py`: already append unknown categories; display order now lists the new 6.
  - `run_arm.py --eval-rows FILE` (modes base / base_test / test): replaces the pool's eval rows and val / test subset
    lists from a `make_eval_splits.py` file; outputs `<tier>-<stem>` and `run_record_<mode>-<stem>.json` (main and
    extended results never overwrite each other). Dry-run: extended test = 24 subsets / 2,400 rows.
  - `run_arm.py --checkpoint-from RUN_DIR` (modes test / ood) + `offline_eval.evaluate_job(checkpoint_from=…)` +
    `campaign.run_one(foreign_checkpoint=…)`: evaluate another run's checkpoint on this recipe's rows. Normal
    evaluation requires the run's own recorded identity (data sources, store), so a Nemotron checkpoint could not be
    evaluated on NEWMIX rows. Guard (`foreign_checkpoint`): 15 settings must match the old run (config adapter /
    architecture / condition / context / dtypes / target_modules, job arm / adapter dtype, bank LoRA, hidden layers,
    target / drafter ids and revisions); the record stores the source run, checkpoint dir and configuration sha256.
    Negative test: r32 recipe vs r64 checkpoint → rejected (bank.lora); static recipe vs generator run → rejected.
  - Tests: offline_eval / campaign / structure 58 passed; scripts run_arm / matrix 49 passed; lint clean.
- **24K training recipes** (planned, not run): `newmix/training_recipe_kl_r64.yaml`; `newmix/static_kl_r64_24k.yaml`
  (`newmix24k-static-lora-attn-r64-3ep-kl`), `newmix/generator_pt256_kl_r64_24k.yaml`
  (`newmix24k-generator-attn-r64-3ep-kl-pt256`, heads per_type); matrices `newmix24k_{static,generator}_r64.yaml`
  (train, eval, test, OOD v4). Dry-run: 4,000 updates, 24,000 train rows, validation every 250, 6 categories.
- **Cross-eval recipes** `examples/dflash-lora/newmix/xeval/` (6 Nemotron checkpoints: MIX24K static r32 / generator
  r32 per-module; ABL24K static r64 / generator r64 pt256; MIX100K static r512 / generator r64 pt256) +
  `newmix/training_recipe_kl_r512.yaml`; runner `scripts/dflash_port/newmix/xeval_old_checkpoints.sh GPU`
  (test + OOD v4 each; tier `newmix-xeval`). All 6 pass the guard (dry).
- **Base evals running on GPU 0** since 13:35 (`scripts/dflash_port/newmix/base_evals.sh`; log
  `/workspace/yusuf/runs/newmix/base_evals.log`).
- **Base drafter results (readiness test passed; `scripts/dflash_port/newmix/base_evals.sh`, 13:35–13:53, GPU 0):**
  τ (accepted length per 16-token block incl. bonus), category mean:

  | Set | rows | math | code | chat | science | roleplay | formal | all |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | validation (main) | 600 | 9.644 | 7.576 | 3.365 | 6.169 | 2.555 | 6.664 | **5.996** |
  | test (main) | 600 | 9.121 | 7.729 | 3.474 | 5.562 | 2.552 | 6.717 | **5.859** |
  | validation (extended) | 1,200 | 9.176 | 7.502 | 3.414 | 6.134 | 2.655 | 6.885 | 5.961 |
  | test (extended) | 1,200 | 9.141 | 7.646 | 3.559 | 5.800 | 2.498 | 6.819 | 5.911 |

  OOD v4 (1,010 rows): all 6.161; aime25 8.240, gsm8k 7.420, humaneval 8.663, livecodebench 7.382, math-reasoning
  7.316, math500 9.070, mbpp 8.583, mt-bench 4.701, qa 3.108, rag 3.810, summarization 2.703, translation 2.941.
  Observations: the base drafter (trained on Nemotron-like math / code / stem / chat) is strong on math / code and
  weak on chat (3.4) and role-play (2.5–2.7): the new domains leave room for adaptation. (Nemotron test base: 7.251.)
- **Bug found and fixed:** `compare_arms.py` globbed all `offline_eval/*` folders and took the last file, so with
  main + extended results it silently reported the extended set. Now `--eval-name` (or `RUN_DIR#NAME`) selects the
  set and it refuses when several exist; `summarize_runs.py` refuses mixed sets likewise.
- **24K store push FAILED: HF "Private storage limit reached for user erdem-erdem"** (111 errors), plus the
  128-commits / hour rate limit (35 × 429). 3,223 files / 0.09 TB reached the private repo
  `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix24k` before it stopped. Earlier stores were public, so they never
  hit this. **Needs a user decision** (public / plan upgrade / don't publish stores — they are reproducible from the
  pushed trajectories with `fill_stores.sh`).
- **Cross-eval of the 6 Nemotron checkpoints running on GPU 0** since 13:54 (log `/workspace/yusuf/runs/newmix/xeval.log`).
- **User: push the stores public.** 24K store repo switched to public (`update_repo_settings private=False`) and the
  push resumed with `--visibility public` (log `/workspace/yusuf/runs/newmix/push_store_24k_public.log`). The 100K
  store will be pushed public after its fill. (Trajectories and OOD v4 repos stay private.)
- **Cross-evaluation done** (12 evals, 13:54–15:00): see `XEVAL.md`. Every Nemotron checkpoint gains +0.18 to +0.25 τ
  over base on the new test and on OOD v4 (all CIs > 0); generator − static: tie at 24K (r32, r64), static ahead at
  100K (−0.025 [−0.037, −0.013] test, −0.025 [−0.040, −0.008] OOD). Smallest gains on role-play and chat.
- **100K fill (train + eval rows) done 14:32**: 104,400 rows; online ≡ offline 32 rows: full 26.0 / summary 4.0 /
  tokens 0 (same pattern as 24K); OOD v4 pass running.
- **24K public push aborted again**, now only on the HF commit rate limit (128 commits / hour; 46 × 429), not storage.
  `scripts/dflash_port/newmix/push_store_retry.sh` reruns the resumable push after 35 min pauses until `hub.json`
  exists (log `/workspace/yusuf/runs/newmix/push_store_24k_retry.log`).
- **100K store filled** (`output/dflash-lora/activation-store-newmix100k`): 104,400 rows (102,000 train + 1,200 + 1,200
  extended eval rows) + OOD v4 1,010 rows; no pending files; fill records `fills/20261120T120802Z.json`,
  `fills/20261120T143505Z.json`. Detailed check (`fills/compare_detail-20261120T144009Z.json`): stored vs batched
  fresh bit-identical on all 32 rows / layers; vs alone 28 / 32 identical, the same 4 short rows (119–147 tokens) as
  in the 24K store; alone extraction deterministic. Store correct.
- **100K public push queued** after the 24K push (`push_store_retry.sh`, `MAX_ATTEMPTS=40`; commit rate limit is per
  account; log `/workspace/yusuf/runs/newmix/push_store_100k_retry.log`).

## Phase 3 — user mandate (4 trainings end to end), 2026-11-20
- **User:** 4 trainings (24K and 102K × static r64 and generator r64, 3 epochs), then val / test (100 / domain) / OOD v4
  evals, W&B for every training, models to HF, results docs, commits, and a final visual artifact (incl. NEWMIX vs
  Nemotron 24K relative gains and per-domain analysis). User away. Logins: cached W&B / HF used; the keys pasted in
  chat were not written anywhere.
- **102K recipes:** `newmix/{static_kl_r64,generator_pt256_kl_r64}_100k.yaml` (17 subsets × 6, 17,000 updates,
  validation every 500, store `activation-store-newmix100k`); matrices `newmix100k_{static,generator}_r64.yaml`.
- **Launched 15:09** (`run_lane.sh`, logs `/workspace/yusuf/runs/newmix/lanes/lane{0,1}.log`): GPU 0 static 24K → 100K,
  GPU 1 generator 24K → 100K. W&B project `dyn-spec-dflash-v1`, run `dflash-newmix24k-static-lora-attn-r64-3ep-kl-gseed42`
  (5a1ae0b23f6c24e2) and the generator run. Generator parameters 448,790,720 (= MIX100K design). 24K ETA ≈ 2 h 10 min
  (≈ 1.8 s / update static, ≈ 2.0 s generator; RSS ≈ 131–135 GiB per process).
- **Handoff (session usage limit reached, ≈ 15:30):** everything below keeps running without the agent:
  lanes `run_lane.sh` GPU 0 (static 24K → 102K) and GPU 1 (generator 24K → 102K), each: train → eval → test → OOD v4
  → HF push (public, background `push_matrix.py`, logs `/workspace/yusuf/runs/newmix/lanes/push_*.log`); store pushes
  (`push_store_retry.sh`, 24K then 100K). **Still to do by the next session:** check lane logs / HF pushes; run
  `scripts/dflash_port/newmix/analysis.py` (→ `output/dflash-lora/newmix/analysis/analysis.json`); write
  `reporting/dflash/NEWMIX.md` and the results artifact (curves, per-domain, NEWMIX vs Nemotron 24K relative gains).
- **24K static r64 done** (GPU 0; train 131 min, 15:09–17:20; eval 6.3 min, test 1.6, OOD 1.7; HF push in background).
  Test (600 rows) τ 6.102 vs base 5.859: **+0.242 [+0.221, +0.264]** (Nemotron-trained ABL24K static r64 on the same
  rows: +0.182 [+0.160, +0.206]). Per domain Δτ: math +0.238, code +0.312, chat +0.111, science +0.208, roleplay
  +0.096, **formal +0.489** (Nemotron checkpoint: +0.227 / +0.257 / +0.098 / +0.201 / +0.059 / +0.251). OOD v4:
  +0.225 [+0.204, +0.245] (Nemotron checkpoint +0.181). GPU 0 moved on to the 102K static run (17:32).
- **Bug found and fixed (compare_arms):** a run folder holds the base drafter's records (stage `base`) next to the
  trained arm's (`pretraining`); `load_rows` took the last file of either. Now it refuses when two stages match;
  select with `RUN_DIR#NAME!stage`. `analysis.py` reads trained arms from `pretraining` explicitly. (A first,
  wrong comparison read the trained file as "base" and showed +0.000; caught because it was exactly zero.)
- **24K generator r64 done** (GPU 1; train 141 min; evals 7.7 / 1.8 / 1.8 min). Analysis (5,000 resamples):
  generator − static **+0.061 [+0.045, +0.077] test**, +0.061 [+0.045, +0.077] validation (checked: different
  rows, different per-domain values; the overall Δ coincides), OOD v4 −0.019 [−0.038, −0.001]. Per domain (test):
  formal +0.228, roleplay +0.057, code +0.047, math +0.015, science +0.017, chat +0.003. vs base: static +0.242
  (+5.0 % acceptance rate), generator +0.303 (+6.2 %). LoRA similarity: η² 0.73, centroid accuracy 0.82, dyn_ratio
  0.26, effective rank 3.2. No donor ablations (pool jobs have no donor subsets) → reading controls still to do.
- **HF (public):** static @ a0f26045, generator @ f88636ee; **24K store @ dee6e7f1** (54,820 entries, 1.53 TB). 100K
  store push started after it.
- Report started: `reporting/dflash/NEWMIX.md` (24K section).
- **Results page started** (Data artifact https://claude.ai/artifact/MGQfFU1j2M2k8HKFNhtsuu, private until shared): 10 fixed
  JSON datasets (`export_page_data.py` output, each carrying its code) uploaded; page source
  `scripts/dflash_port/newmix/page/index.html` (sections: key figures, vs base, NEWMIX vs Nemotron relative gains,
  per domain / sub-domain / formal task, OOD v4 per benchmark, training curves + W&B loss, data; every figure with
  "what it tests / how / what it means"). Scripts parse (esprima); the page has not been rendered by a viewer yet
  (nobody had it open). Will be updated with the 102K results.
- **NEWMIX vs Nemotron 24K (relative acceptance-rate gain over each family's base, own test sets):** NEWMIX 24K static
  +5.0 %, generator +6.2 %; Nemotron MIX24K static r32 +3.1 %, generator r32 +3.5 %; ABL24K r64 (2 ep) static +3.2 %,
  generator +3.5 %. NEWMIX base τ is lower (5.86 vs 7.25): more headroom.
- **102K runs training** (static since 17:32, generator since 17:43). Reading controls queued
  (`scripts/dflash_port/newmix/queue_controls.sh`, log `/workspace/yusuf/runs/newmix/controls.log`): starts when both
  lanes are done, runs GENDIAG `controls.py` (own / swap same-domain / swap cross-domain / mean condition / average
  LoRA …) on the 24K (GPU 0) and 102K (GPU 1) generators' validation rows; kept off the GPUs during training to avoid
  host-RAM contention.

## 2026-11-21

- **102K static r64 done** (GPU 0; lane finished 02:38 UTC, train ≈ 8 h 50 min + evals). Analysis (1,000 resamples,
  rerun at 5,000 when the generator is in): test **6.138** (+0.278 [+0.254, +0.303] vs base, +5.7 % acceptance rate),
  validation 6.259 (+0.264), OOD v4 6.408 (+0.246). **102K − 24K static: +0.036 [+0.026, +0.046] test**, +0.031
  validation, +0.022 [+0.010, +0.034] OOD, i.e. 4.25× the data buys ≈ 15 % more gain. The 24K generator (test 6.163)
  is still above the 102K static on test. vs Nemotron MIX100K static r512 checkpoint on NEWMIX sets: +0.032 test,
  −0.004 OOD (tie). Model push to HF started by the lane.
- 102K store public push: still in the retry loop (429 commit rate limit; attempt 5 failed 02:24, resumable).
- **102K generator r64 done** (GPU 1; lane finished 03:28 UTC). Reading controls started 03:28 (both GPUs).
- **HF public storage quota full (blocking).** From ≈ 20:00 on 2026-11-20 every commit of the 102K store push returned
  "You have exceeded your public storage space"; the retry loop kept failing (561 such errors), and the 102K
  static model push failed with the same error. State: store repo
  `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix100k` @ a9bb9bd6 has 47,350 files (partial; no hub.json written
  locally, so the store is NOT published); model repos `…newmix100k-static-lora-attn-r64-3ep-kl` @ e6699327 and
  `…newmix100k-generator-attn-r64-3ep-kl-pt256` @ 0e60330f exist but hold only `.gitattributes`. Retry loop stopped
  03:35 (pointless until quota is freed). Nothing on HF was deleted (needs the user's decision). To finish once quota is
  available: `scripts/dflash_port/newmix/push_store_retry.sh output/dflash-lora/activation-store-newmix100k
  erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix100k` (resumes) and `run_arm.py … --mode push` per run (lane
  publish command in `/workspace/yusuf/runs/newmix/lanes/push_newmix100k_*.log`). Checkpoints are local under
  `/workspace/yusuf/runs/dflash/newmix100k/`.
- **Final analysis (5,000 resamples):** 102K generator test 6.273 (+0.413 vs base, +8.5 % acceptance rate), val
  6.386, OOD 6.428. **102K generator − static +0.135 [+0.117, +0.154] test, +0.126 val, +0.020 [+0.001, +0.039] OOD.**
  102K − 24K: generator +0.110, static +0.036. Formal +0.465 / code +0.138 hold most of the gap; science / chat ≈ 0.
- **Reading controls done (03:52, ≈ 23 min each).** 24K: centroid −0.001 (domain router), swap_same −0.015,
  swap_cross −0.074, mean −0.029. 102K: centroid −0.016 [−0.027, −0.006], swap_same −0.049, swap_cross −0.181, mean
  −0.092; pca_8 recovers own. Details and the gap decomposition: `reporting/dflash/NEWMIX.md` § Reading controls.
- Report completed (`reporting/dflash/NEWMIX.md`); page datasets re-exported (+ `controls`).
