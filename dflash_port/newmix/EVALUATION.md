# NEWMIX evaluation sets (decided with the user, 2026-11-20)

## What was used before (the reason for the choices below)

| | EAGLE-3 generator work (`examples/eagle3-lora/benchmark_suite.yaml`) | DFlash port (MIX24K, MIX100K) |
|---|---|---|
| In-distribution | Nemotron math / code / stem / chat validation prompts, 50 per category | Stored Nemotron rows: M0 200; math10k, MIX24K and MIX100K 500 validation + 500 test (200 math + 100 each code / stem / chat) |
| OOD | `RedHatAI/speculator_benchmarks`: HumanEval, math_reasoning, summarization, 50 each | Same 3 benchmarks: OOD v2 50 each; OOD v3 80 each (240) |
| Measure | Live serving (vLLM + GuideLLM), 256 tokens, concurrency 1/2/4/8 | Teacher-forced τ on Qwen3-8B answers capped at 256 tokens |

- GSM8K, MATH-500, AIME, MBPP and LiveCodeBench were never used.
- OOD v3 cut off 72 / 80 HumanEval answers and 34 / 80 math answers at 256 tokens.

## In-distribution (new dataset)

All rows come from the dataset's own validation / test splits. The curation decontaminated them and removed
neighbours of train rows; `make_eval_splits.py` re-checked them against all 102,000 train rows by id, prompt and
full sequence, with 0 overlaps. Both sets are stratified by sub-domain: a seeded shuffle within each sub-domain, then
round-robin over sub-domains. Formal is SQL / Lean / TikZ in thirds.

| Set | Validation | Test | File |
|---|---|---|---|
| **Main** | 100 per category (600), subsets {0, 2} | 100 per category (600), subsets {1, 3} | `examples/dflash-lora/newmix/eval_splits.json` |
| Extended | 200 per category (1,200), subsets {0, 2, 4, 6} | 200 per category (1,200), subsets {1, 3, 5, 7} | `examples/dflash-lora/newmix/eval_splits_200.json` |

- The main sets are the first halves of the extended ones.
- Answers are capped at 4,096 tokens, the same as train.
- **Headline:** equal-weight mean over the 6 categories, plus a per-category breakdown.

## OOD v4 (the OOD set from now on)

`output/dflash-lora/ood-v4`, HF `erdem-erdem/dyn-spec-dflash-ood-v4` @ a2d39632 (private).
Built by `scripts/dflash_port/newmix/build_ood_v4.{py,sh}`.

- **Prompts:** Qwen3 chat template, thinking off. Selected with the fork's seeded round-robin over source categories
  (seed 42).
- **Answers:** Qwen3-8B with the r0001 sampling settings, **capped at 1,024 tokens** (user).

| Subset | Source (pinned) | Rows | Answers at the cap |
|---|---|---:|---:|
| mt-bench | RedHat `question.jsonl` (MT-Bench first turns) | 80 | 5 |
| translation | RedHat | 80 | 0 |
| summarization | RedHat | 80 | 0 |
| qa | RedHat | 80 | 1 |
| math-reasoning | RedHat | 80 | 0 |
| rag | RedHat | 80 | 3 |
| humaneval | RedHat `HumanEval.jsonl` (= openai_humaneval) | 100 of 164 | 1 |
| gsm8k | openai/gsm8k test, minus math_reasoning duplicates | 100 | 0 |
| math500 | HuggingFaceH4/MATH-500 | 100 | 23 |
| aime25 | math-ai/aime25 (all there is) | 30 | 28 |
| mbpp | mbpp sanitized test, prompt + asserts | 100 | 4 |
| livecodebench | code_generation_lite v6 (2025 problems), LCB prompt wording | 100 | 8 |
| **total** | | **1,010** | **73** |

**Contamination check** (MATH-500, AIME25, MBPP and LCB were not part of the curation's decontamination):

- **Rule:**
  - A train prompt that shares a word 13-gram with the benchmark's own problem text is a candidate match. The template
    wrapper is excluded from the problem text.
  - The OOD prompt is dropped if ≥ 40 % of its word 5-grams occur in that single train prompt.
  - Plain 13-gram matching flagged mostly boilerplate. It flagged AIME's "relatively prime positive integers. Find m+n"
    and LCB's "You are given a sequence A = (A_1, …)". So the threshold was set by reading all 73 pairs scoring ≥ 0.2.
- **Result:**
  - 6 MATH-500 problems were replaced: copies, problems quoted in Lean tasks, and NuminaMath synthetic rewrites with
    different numbers.
  - All other benchmarks are clean.
  - Highest score among the selected prompts: MATH-500 0.39, AIME25 0.35, HumanEval 0.29.
  - Full record: `contamination.json`.
- **Caveat:** MATH-500 is the least out-of-distribution set (NuminaMath's synthetic_math rewrites MATH problems).
  AIME25 and MATH-500 answers are mostly cut at 1,024 tokens, so for them τ measures how answers begin.
