# NEWMIX: activation stores from the new 6-domain prompt dataset

Started 2026-11-20. This folder is the working record of this work: plan (this file), `PROGRESS.md` (dated log of
what was done, results and decisions), `TODO.md` (open items). Results that set a direction get their own file
(e.g. `DECODING_CHECK.md`).

## Request (user, 2026-11-20)

1. Delete the 100K activation store of the Nemotron runs (`output/dflash-lora/activation-store-mix100k`).
2. Fill two activation stores, 24K and 100K rows, from the new curated dataset
   (`erdem-erdem/dyn-spec-train-1.4M-decontaminated`, local `new_training_resources/data/final/v4_refined_pool`),
   with **equal rows from every domain**. Push both to HF.
3. Then **wait** for the user's go. The planned trainings (not started without a go): base drafter vs static LoRA vs
   generator on 24K; static LoRA rank = generator output-LoRA rank; generator < 500M parameters (shared heads first,
   per-module heads later as a comparison).
4. Added by the user (2026-11-20): choose the response decoding from a check on 1,000 diverse prompts:
   **greedy if Qwen3-8B does not loop under greedy, otherwise temperature sampling.**
5. Document everything (plan, progress, todo; results and the evidence behind each direction).

## Pipeline

| Step | What | Output |
|---|---|---|
| 0 | Delete the old 100K store (records kept) | `output/dflash-lora/deleted-store-records/activation-store-mix100k/` |
| 1 | Decoding check: 1,000 prompts (≈ 167 per domain) from the store candidate pool, Qwen3-8B, thinking off, greedy vs the r0001 sampling (T 0.7, top-p 0.8, top-k 20); loop metrics | `DECODING_CHECK.md`, `output/dflash-lora/newmix/decoding-check/` |
| 2 | Code: training / fill code takes its category list from config (`categories`; default = the 4 Nemotron categories, so old recipes are unchanged); bank `Dataset.category` accepts the new names | `src/speculators/...` (regression suite) |
| 3 | Row selection: per domain the first rows by the dataset's `sample_order` (topic round-robin), formal split equally over SQL / Lean / TikZ; 1,000-row subsets; eval rows from the dataset's own validation / test splits | release manifest |
| 4 | Responses: Qwen3-8B (vLLM, `launch_vllm.py responses`, provenance) with the decoding chosen in step 1; trajectory-format rows (`input_ids` = prompt + response, `loss_mask` on the response) | local release `datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/<release>/` |
| 5 | Recipes + eval split file for 24K and 100K | `examples/dflash-lora/newmix/` |
| 6 | Fill both stores (both GPUs), online ≡ offline check on 32 rows, OOD v3 rows | `output/dflash-lora/activation-store-newmix{24k,100k}` |
| 7 | Push trajectories + both stores to HF (private unless the user says otherwise); record SHAs | HF dataset repos |
| 8 | STOP: report, wait for the training go | |

## Design decisions (defaults; changeable)

- **Categories:** `math, code, science, chat, roleplay, formal` (dataset domains math, coding, science,
  general_chat, persona_roleplay, formal_structured).
- **Sizes:** subsets of 1,000 train rows (the pipeline's subset unit). 24K = 4 subsets × 6 = 24,000. "100K" =
  17 subsets × 6 = **102,000** (16,667 per domain does not divide into 1,000-row subsets; 16 subsets would be 96K).
  The 24K rows are subsets 0–3, so they are a subset of the 100K rows (as the Nemotron mix24k ⊂ mix100k).
- **Evaluation (decided with the user, 2026-11-20):**
  - **In-distribution:** 100 validation + 100 test rows per domain (600 + 600), **stratified by sub-domain**
    (round-robin over sub-domains, so they are as equal as availability allows; formal = SQL / Lean / TikZ thirds).
    Drawn from the dataset's own validation / test splits (decontaminated, train neighbours removed in the curation).
    Validation = subsets {0, 2}, test = subsets {1, 3} (50 rows each).
  - **Extended version** also saved and stored: 200 + 200 per domain (validation subsets {0, 2, 4, 6}, test
    {1, 3, 5, 7}); the main sets are its first halves.
  - **OOD v4** (the OOD set from now on; OOD v3 is not carried over): SpecBench-style `RedHatAI/speculator_benchmarks`
    MT-Bench, translation, summarization, qa, math_reasoning, rag (80 each, all there is) + HumanEval 100, GSM8K
    test 100 (not repeating math_reasoning items), MATH-500 100, AIME25 30 (all), MBPP sanitized test 100,
    LiveCodeBench v5/v6 100; ≈ 1,010 rows; Qwen3-8B answers (r0001 sampling) **capped at 1,024 tokens**.
    MATH-500 / AIME25 / MBPP / LiveCodeBench were not in the curation's decontamination: they are checked against
    every train row (13-gram and exact normalized match) and hitting prompts are replaced.
  - Background (what was used before; see PROGRESS 2026-11-20): EAGLE-3 serving suite = Nemotron 50 / category +
    HumanEval / math_reasoning / summarization 50 each, 256-token cap; DFlash offline = Nemotron 500 + 500 stored
    rows, OOD v2 (50 each) / v3 (80 each, 240) of the same three benchmarks with 256-token answers (v3 truncates
    72 / 80 HumanEval answers).
- **Context:** responses capped at min(4,096, 8,192 − prompt tokens); the longest prompt in the pool is 5.4K tokens.
- **Seeds:** selection seed 20261120; response seed 0 (as r0001).

## Phase 2 (user, 2026-11-20): training config, evaluation readiness, comparability

**Decisions:**
- **Config (planned, not started; trainings only on the user's go):** rank 64 for both arms; everything else as
  MIX100K / ABL24K: KL + D-PACE (α 0.5), AdamW lr 1e-4, wd 0.01, clip 0.85, warmup 100, 18 rows / update, one LoRA
  per row, attention q/k/v/o of all 5 drafter layers, coefficient α/r = 2, seed 42.
  - Static LoRA r64 (Nemotron match: ABL24K static r64, 2 ep).
  - Generator = the MIX100K generator exactly: shared heads (`head_sharing: per_type`), decoder 256, condition 32,
    r64, 448,790,720 parameters (< 500M). Nemotron match: ABL24K generator r64 (2 ep) and MIX100K generator.
  - 24K: 3 epochs = 4,000 updates, validation every 250. 102K: 3 epochs = 17,000 updates, validation every 500.
  - Later: per-module heads as a comparison (must stay < 500M: decoder ≈ 128 or rank 32).
- **Comparability:** (a) config match (relative gaps: generator − static, − base); (b) **old Nemotron checkpoints
  evaluated on the new sets** (new test 100 / category + OOD v4). Not chosen: adding Nemotron eval rows to the new
  stores.
- **Evaluation readiness (now, GPU 0):** comparison scripts take any category set (6 new + OOD v4 subsets); an eval-rows
  override so one trained run can be evaluated on the main or the extended (200 + 200) rows; base-drafter evals
  (`base`, `base_test`, `base_ood`) on the 24K store as the end-to-end test (= the "base drafter" arm).

**Steps:**
1. Code: generic categories in `compare_arms.py` / `summarize_runs.py`; `run_arm.py --eval-rows FILE`.
2. Training recipes for 24K (static r64, generator r64) and matrices, dry-resolved only.
3. Base evals on GPU 0 (main val / test, extended val / test, OOD v4).
4. Old checkpoints (MIX24K r32 static / generator, ABL24K r64 static / generator, MIX100K static r512 / generator r64)
   evaluated on new test + OOD v4: needs a recipe whose drafter / adapter matches the checkpoint but whose rows come
   from the new store (to be designed; the checkpoints are on HF).
5. Estimates (from the Nemotron run records): 24K 3 ep ≈ 2.5–3 h per arm; 102K 3 ep ≈ 10–12.5 h; val eval
   ≈ 8–9 min, test ≈ 3 min, OOD v4 ≈ 4–6 min.

## Phase 3 (user mandate 2026-11-20, user away): 4 trainings end to end + final artifact

- **Runs (3 epochs each, rank 64, KL + D-PACE, W&B on, models pushed to HF public after each run):**

  | Lane | First | Then |
  |---|---|---|
  | GPU 0 | `newmix24k-static-lora-attn-r64-3ep-kl` (4,000 updates, val every 250) | `newmix100k-static-lora-attn-r64-3ep-kl` (17,000 updates, val every 500) |
  | GPU 1 | `newmix24k-generator-attn-r64-3ep-kl-pt256` | `newmix100k-generator-attn-r64-3ep-kl-pt256` |

  Matrices `examples/dflash-lora/matrices/newmix{24k,100k}_{static,generator}_r64.yaml`: train → eval (validation,
  main 100 / domain) → test (main 100 / domain) → OOD v4. Launched with `scripts/dflash_port/run_lane.sh`.
- **Expected time:** 24K ≈ 3 h per arm; 102K ≈ 10–12.5 h per arm; all done ≈ 15–16 h after launch.
- **After the runs:** comparisons (`compare_arms.py`, paired bootstrap): each arm vs base, generator vs static,
  100K vs 24K, per domain; NEWMIX 24K vs Nemotron 24K (relative gains: τ and acceptance rate over the base drafter on
  each run's own eval set, in %); training curves from `result.json` history / W&B; report `reporting/dflash/NEWMIX.md`;
  results page (artifact) with every figure explained (what it tests, how, what it means).
