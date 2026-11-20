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
- **Evaluation rows:** 100 validation + 100 test per domain (600 + 600), drawn from the dataset's own validation /
  test splits (disjoint from train by construction in the curation, decontaminated), plus OOD v3 (240 rows).
- **Context:** responses capped at min(4,096, 8,192 − prompt tokens); the longest prompt in the pool is 5.4K tokens.
- **Seeds:** selection seed 20261120; response seed 0 (as r0001).
