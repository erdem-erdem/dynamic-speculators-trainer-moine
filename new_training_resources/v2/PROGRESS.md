# v2 — progress (living)

Plan: `PLAN.md`. Update this file at every step: tick the box, add the measured numbers, add a log line.
Status keys: `[ ]` to do · `[~]` in progress · `[x]` done · `[!]` blocked / needs you.

## Resume point

P0–P4 done. P5 code + `v2/config_v2.yaml` ready and dry-run with provisional thresholds. **Waiting at the P3 gate: thresholds per domain, math size, coding size.** After your answer: `./run.sh scripts/v2/p5_refine.py`, then P5 exports.

## Your requests and how each is addressed

| # | Request (2026-11-19) | Addressed by | Status |
|---|---|---|---|
| R1 | Science: halve the reserve share (32 % → ~16 %) | P5 step 4 | [ ] |
| R2 | science/math stays in science | no change; kept in P5 | [x] decided |
| R3 | Formal: TikZ down to about Lean / SQL size, varied | P3 clusters + P5 spread, balanced by TikZ `source` | [ ] |
| R4 | Role-play: 166K, less redundancy | P1 question / character ids + P3 groups + P5 caps | [ ] |
| R5 | Math 350–400K | P5 caps (orca_math, openers) + cluster spread | [ ] |
| R6 | Coding 230–250K, ~200K if redundancy is high | P3 dup rate decides; P5 language / pass-rate balance | [ ] |
| R7 | More variety in properties, sources, domains | P1 features + P3 clusters + P5 balancing | [ ] |
| R8 | No new sources, no judge LLMs, lightweight | plan scope | [x] decided |
| R9 | Cheap, fast benchmark-overlap control | P4 | [ ] |
| R10 | Keep the full pool; build quality subsets of it | v2 writes only to `data/processed/v2/`, `data/final/refined_*` | [x] decided |
| R11 | Document v1 steps; v2 files separate | `../v1/PHASES.md`, `v2/` | [x] |
| R12 | New val/test from v2 (no v1 holdout) | P5 holdout | [x] decided |
| R13 | Old in-distribution tests retired; keep OOD tests clean (+ GSM8K, MT-Bench) | P4 | [x] decided |

## Phase checklist

### P0. Setup
- [x] Approve plan + embedding model (Qwen3-Embedding-0.6B)
- [x] Model downloaded to `.hf_cache/hub` (Qwen/Qwen3-Embedding-0.6B @ 97b0c614)
- [x] Runtime: repo `.venv` transformers 5.17 + torch 2.13, sdpa, bf16 (no installs). GPU 0 only (script asserts `CUDA_VISIBLE_DEVICES=0`)
- [x] Commit the v2 docs

### P1. Cheap features (CPU)
- [x] `scripts/v2/p1_features.py`, test on 1,000 rows
- [x] Full run: 1,981,518 rows in 20 s → `data/processed/v2/features/`, stats `v2/p1_stats.json`, log `logs/v2_p1_features.log`
- [x] Template-opener report in the log. Openers are source boilerplate (not a variety signal) in magicoder ("you are tasked with…" 82 %), tulu-code ("write a python function to…"), lean (theorem headers), sql ("**User**:"); they are a real signal in math / science / persona / tikz

### P2. Embeddings (GPU 0)
- [x] Smoke test 2,000 rows per file: cos(text, lowercased copy) 0.91–0.998, cos(random pair) 0.05–0.54; ~190K tokens/s (compute-bound)
- [x] Full run: 1,981,518 prompts + 19,963 character profiles + 2,163 OOD prompts, ~75 min on GPU 0, 3.9 GB (`data/processed/v2/emb/`, `logs/v2_p2_embed.log`)

### P3. Same-meaning dedup + clusters
- [x] Global top-16 cosine kNN (62 s on GPU 0); dup-rate table `audit/v2/semdup_rates.csv`; cross-domain `audit/v2/semdup_cross_domain.csv` (≤ 0.25 % of rows at ≥ 0.95, ignored); pair samples per bin in `audit/v2/semdup_samples/{domain}.md`
- [!] **GATE — you pick thresholds per domain** (recommendation in the gate section below)
- [x] Dup rate per sub-domain measured (table below); groups + keep flags are made in P5 from the chosen thresholds
- [!] **GATE — coding size** (0.93 → ~223K, 0.90 → ~192K)
- [x] k-means per sub-domain, k = clip(√n, 20, 600): 34–600 clusters, largest cluster ≤ 1.1 % of its sub-domain (`data/processed/v2/clusters/`, `v2/p3_cluster_stats.json`)

### P4. Benchmark overlap
- [x] Benchmark list: RedHatAI/speculator_benchmarks @ 2ae86aff (8 files: HumanEval, math_reasoning, summarization, qa, question/MT-Bench, rag, tool_call, translation) + openai/gsm8k test
- [x] Files downloaded (924 lines; `question` = `writing`; math_reasoning is GSM8K-style) + GSM8K test 1,319 → 2,163 prompts (`scripts/v2/bench.py`). Matcher `scripts/v2/p4_bench.py`: 13-word shingles (≥ 8 word tokens, so number runs don't match) + embedding cosine ≥ 0.90 + KodCode `benchmark_similarity` ≥ 0.90
- [x] Run (~2 min): **509 rows flagged** (kodcode 474 · math 23 · tikz 3 · persona 4 · science 6 · other 3); by OOD set: HumanEval 214, KodCode label 296, question/MT-Bench 41, GSM8K 15, tool_call 6, qa 2. Conservative (some flags are same-topic, not copies; e.g. a TikZ figure quoting a GSM8K problem is a true hit). Examples `audit/v2/bench_hits_examples.md`

### P5. Refined recipe + exports
- [ ] `refined` section in `config.yaml`; sampler supports cluster round-robin + extra balance keys
- [ ] Test on 1,000 rows
- [ ] `refined_pool` export; `refined_1m` export; leak check
- [x] Holdout policy: new val/test from the refined pool (`data/processed/v2/holdout.parquet`)

### P6. Report
- [ ] `v2/REPORT.md` (v1 vs v2 tables)
- [ ] Dashboard updated
- [ ] Final commit


## Gate after P3 (2026-11-19) — your decisions

Share of rows removed by same-meaning dedup (keep one per group) at each cosine threshold:

| sub-domain | rows | 0.90 | 0.93 | 0.95 | 0.97 |
|---|---:|---:|---:|---:|---:|
| coding/kodcode | 172,655 | 45.7 % | 30.2 % | 19.5 % | 9.6 % |
| coding/magicoder | 74,786 | 3.7 % | 2.1 % | 1.2 % | 0.6 % |
| coding/tulu_personas_code | 34,941 | 24.5 % | 16.7 % | 11.4 % | 6.2 % |
| math (all subs) | 497,031 | ~55 % | ~41 % | ~29 % | ~17 % |
| science (all subs) | 269,711 | 10 % | 5.4 % | 3.2 % | 1.6 % |
| general_chat (all subs) | 204,788 | 0.5 % | 0.2 % | 0.1 % | 0.0 % |
| formal/lean | 94,884 | 94.7 % | 84.7 % | 72.9 % | 52.9 % (0.98: 35.7 %, 0.99: 15.2 %) |
| formal/tikz | 366,756 | 34.3 % | 17.4 % | 10.2 % | 5.2 % |
| formal/sql | 82,795 | 1.3 % | 0.4 % | 0.2 % | 0.0 % |
| persona (question text) | 183,171 | 49.9 % | 48.7 % | 48.2 % | 48.0 % (mostly the intended same question × several characters) |

What the samples show (`audit/v2/semdup_samples/`):
- **math:** ≥ 0.93 are the same problem with numbers or one condition changed (NuminaMath synthetic variants); 0.90–0.93 related but different problems.
- **coding (KodCode):** ≥ 0.93 the same task re-worded or re-signed; 0.90–0.93 mostly the same task too.
- **lean:** embeddings put different inequalities at 0.95–0.97; only ≥ 0.98 are the same theorem with renamed hypotheses.
- **tikz:** ≥ 0.95 the same figure described twice; 0.90–0.95 similar layouts.

Recommended (provisional in `v2/config_v2.yaml`) and the dry-run result (`logs/v2_p5_dry.log`, after OOD drop, dedup, opener cap, caps):

| domain | threshold | refined pool | vs your target |
|---|---|---:|---|
| general_chat | 0.93 | 203,091 | all |
| math | 0.95 | **334,095** | below 350–400K (see decision 2) |
| coding | 0.93 | **222,856** | between 200K and 250K (decision 3) |
| science | 0.93 | 155,133 (reserve 16 %) | halved reserve |
| persona_roleplay | 0.95 (question groups) | 165,873 (≤ 2 characters per question, ≤ 10 rows per character) | ≈ 166K |
| formal: sql / lean / tikz | 0.95 / **0.98** / 0.95 | 82,668 / 60,988 / 75,000 | tikz ≈ lean–sql level |
| **total** | | **1,159,656** | |

Decisions:
1. Thresholds as recommended?
2. Math: (a) 0.95 → ~334K (fewer near-copies), (b) 0.97 → ~400K (keeps number-changed variants), (c) 0.95 with looser source caps → ~343K.
3. Coding: (a) 0.93 → ~223K, (b) 0.90 → ~192K.

## Measurements

| Phase | Measure | Value |
|---|---|---|
| — | — | — |

## Log

- 2026-11-19 — Plan and progress files written; v1 record in `../v1/PHASES.md`. Checked: science pool tiers
  (strict 138,204 · tier 1 49,135 · tier 2 82,372); GPU 0 free; `.venv-vllm` has vLLM 0.31; no faiss / sklearn,
  so kNN and k-means will use torch.
- 2026-11-19 — science/math examined: 28.5 % proof prompts vs 1.4 % in math domain; university topics. You decided to
  keep it in science.
- 2026-11-19 — Decisions: Qwen3-Embedding-0.6B; new holdout from v2; old in-distribution (Nemotron trajectory) tests retired; overlap check only against the OOD sets (RedHatAI/speculator_benchmarks, as in `ood_set.py` / `external_validation.py`) + GSM8K.
- 2026-11-19 — P0/P1 done; P2 started on GPU 0 (process verified on bus 1B = GPU 0; GPU 1 belongs to another agent).
- 2026-11-19 — P2 done (~75 min). P3 kNN / report / clusters done. P4: fixed two issues (number-run shingles matched any number list; tool_call ids repeat) → 509 flagged. P5 dry run; fixed a sampler bug in `s4_assemble.sample_domain` (missing values were capped under "*"; v1 cap columns have no missing values, so v1 exports are unaffected). Stopped at the P3 gate.
