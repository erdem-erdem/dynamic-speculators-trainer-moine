# v2 — progress (living)

Plan: `PLAN.md`. Update this file at every step: tick the box, add the measured numbers, add a log line.
Status keys: `[ ]` to do · `[~]` in progress · `[x]` done · `[!]` blocked / needs you.

## Resume point

**v2 built (2026-11-19).** Refined pool 1,394,128 rows (`data/final/refined_pool/`, Parquet) and `data/final/refined_1m/`
(999,334, Parquet + JSONL); validation 18,000 / test 18,000 shared by both. Report: `v2/REPORT.md`. Open: dashboard
update (P6), your review. Rebuild: `./run.sh scripts/v2/p3b_lexical.py` → `./run.sh scripts/v2/p5_refine.py` →
`./run.sh scripts/s4_assemble.py --profile v2 --mix refined_1m --full --skip-leak-check --no-jsonl --name refined_pool`
and `... --mix refined_1m --skip-leak-check` → `./run.sh scripts/v2/p6_report.py`.

## Your requests and how each is addressed

| # | Request (2026-11-19) | Addressed by | Status |
|---|---|---|---|
| R1 | Science: halve the reserve → **superseded**: science ~180K (natural count), reserve as needed | P5 | [x] 180,001; reserve 26.4 % of train, tier 1 only |
| R2 | science/math stays in science | no change; kept in P5 | [x] decided |
| R3 | Formal: TikZ down to about Lean / SQL size, varied, natural counts | P5 cluster round-robin + near-copy demotion | [x] tikz 80,025 · lean 87,881 · sql 74,784 |
| R4 | Role-play: 166K, less redundancy | P5 question groups, ≤ 4 characters per question, ≤ 12 rows per character, repeats ordered last | [x] 166,000; 1.78 rows per question (v1 1.92) |
| R5 | Math ≥ 350K | P5 | [x] 361,942 |
| R6 | Coding ~240K | P5 | [x] 240,029 |
| R7 | More variety | P5 | [x] see `v2/REPORT.md` §4–6 (cluster evenness, sources) |
| R8 | No new sources, no judge LLMs, lightweight | plan scope | [x] decided |
| R9 | Cheap, fast benchmark-overlap control | P4 | [x] 509 rows excluded |
| R10 | Keep the full pool; build quality subsets of it | v2 writes only to `data/processed/v2/`, `data/final/refined_*` | [x] decided |
| R11 | Document v1 steps; v2 files separate | `../v1/PHASES.md`, `v2/` | [x] |
| R12 | New val/test from v2 (no v1 holdout) | P5 holdout | [x] decided |
| R13 | Old in-distribution tests retired; keep OOD tests clean (+ GSM8K, MT-Bench) | P4 | [x] |
| R14 | Don't lose different rows that embeddings rate as similar (Python, Lean, TikZ) | P3b word overlap + Lean canonical form; delete only copies, demote near-copies | [x] |
| R15 | 3K val + 3K test per domain; formal 1K + 1K per sub-domain; no MinHash after splitting | P5 holdout | [x] |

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
- [x] Gate answered 2026-11-19: delete copies only (cosine ≥ 0.95 and word Jaccard ≥ 0.5; Lean canonical form or cosine ≥ 0.99 and Jaccard ≥ 0.8), demote near-copies (cosine ≥ 0.93; Lean 0.97)
- [x] Dup rate per sub-domain measured (table below); groups + keep flags are made in P5 from the chosen thresholds
- [x] Coding ~240K (you); math ≥ 350K; science ~180K
- [x] k-means per sub-domain, k = clip(√n, 20, 600): 34–600 clusters, largest cluster ≤ 1.1 % of its sub-domain (`data/processed/v2/clusters/`, `v2/p3_cluster_stats.json`)

### P4. Benchmark overlap
- [x] Benchmark list: RedHatAI/speculator_benchmarks @ 2ae86aff (8 files: HumanEval, math_reasoning, summarization, qa, question/MT-Bench, rag, tool_call, translation) + openai/gsm8k test
- [x] Files downloaded (924 lines; `question` = `writing`; math_reasoning is GSM8K-style) + GSM8K test 1,319 → 2,163 prompts (`scripts/v2/bench.py`). Matcher `scripts/v2/p4_bench.py`: 13-word shingles (≥ 8 word tokens, so number runs don't match) + embedding cosine ≥ 0.90 + KodCode `benchmark_similarity` ≥ 0.90
- [x] Run (~2 min): **509 rows flagged** (kodcode 474 · math 23 · tikz 3 · persona 4 · science 6 · other 3); by OOD set: HumanEval 214, KodCode label 296, question/MT-Bench 41, GSM8K 15, tool_call 6, qa 2. Conservative (some flags are same-topic, not copies; e.g. a TikZ figure quoting a GSM8K problem is a true hit). Examples `audit/v2/bench_hits_examples.md`

### P5. Refined recipe + exports
- [x] `scripts/v2/p3b_lexical.py`: word-3-gram Jaccard of 1.92M kNN pairs (cosine ≥ 0.93, same domain) + Lean canonical forms (1,941 copies)
- [x] Recipe in `v2/config_v2.yaml`; `scripts/v2/p5_refine.py` (dry runs, then real run, ~2.5 min)
- [x] `refined_pool` (1,394,128) and `refined_1m` (999,334; role-play 666 short) exports via `s4_assemble.py --profile v2`; MinHash leak check skipped (your decision)
- [x] Holdout: 3K val + 3K test per domain (formal 1K + 1K per sub-domain) from the refined pool, round-robin over clusters; near-copies of holdout rows and same SQL database / role-play question removed from the pool (`data/processed/v2/holdout.parquet`)

### P6. Report
- [x] `v2/REPORT.md` (v1 vs v2 tables; `scripts/v2/p6_report.py`)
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
| P5 | refined pool per domain | general_chat 203,466 · math 361,942 · coding 240,029 · science 180,001 · persona 166,000 · formal 242,690 (sql 74,784 · lean 87,881 · tikz 80,025) |
| P5 | true copies deleted | math 102,039 · coding 6,985 · formal 22,862 · science 4,035 · general 69 · persona 2,724 |
| P5 | science train reserve | 26.4 % (tier 1 only) |
| P6 | 1M evenness (tikz / algebra / kodcode, `eff`) | v1 87.8 / 89.7 / 90.0 % → v2 99.0 / 99.3 / 97.2 % |
| P6 | NuminaMath orca_math share in 1M | v1 25.0 % → v2 14.1 %; olympiads 17.7 % → 28.5 % |

## Log

- 2026-11-19 — Plan and progress files written; v1 record in `../v1/PHASES.md`. Checked: science pool tiers
  (strict 138,204 · tier 1 49,135 · tier 2 82,372); GPU 0 free; `.venv-vllm` has vLLM 0.31; no faiss / sklearn,
  so kNN and k-means will use torch.
- 2026-11-19 — science/math examined: 28.5 % proof prompts vs 1.4 % in math domain; university topics. You decided to
  keep it in science.
- 2026-11-19 — Decisions: Qwen3-Embedding-0.6B; new holdout from v2; old in-distribution (Nemotron trajectory) tests retired; overlap check only against the OOD sets (RedHatAI/speculator_benchmarks, as in `ood_set.py` / `external_validation.py`) + GSM8K.
- 2026-11-19 — P0/P1 done; P2 started on GPU 0 (process verified on bus 1B = GPU 0; GPU 1 belongs to another agent).
- 2026-11-19 — P2 done (~75 min). P3 kNN / report / clusters done. P4: fixed two issues (number-run shingles matched any number list; tool_call ids repeat) → 509 flagged. P5 dry run; fixed a sampler bug in `s4_assemble.sample_domain` (missing values were capped under "*"; v1 cap columns have no missing values, so v1 exports are unaffected). Stopped at the P3 gate.
- 2026-11-19 — Recipe changed after your review: copies need meaning AND wording overlap; near-copies demoted, not deleted; natural ("~N") counts; holdout 3K + 3K. Fixed the round-finishing rule (it first pulled in cap-blocked rows). Built refined_pool + refined_1m; v2/REPORT.md written.
- 2026-11-19 — Fixed val/test assignment (alternate inside each sub-domain; same rows, balanced composition), re-exported. Release package `release/` (`scripts/release/build_release.py`, `figures.py`): README (end-to-end documentation, no v1/v2 split), LICENSE.md, 8 figures, stats.json. Pushed privately to `erdem-erdem/dyn-spec-train-1.4M` (commit 65af35f0): 1,358,128 / 18,000 / 18,000.
- 2026-11-19 — Overlap check vs mlabonne/open-perfectblend @ af60f3c1 (`scripts/perfectblend/`, report `audit/perfectblend/REPORT.md`): v1 pool 149,436 copies (7.5 %), v2 refined 82,249 (5.9 %); 94 % of v2 copies are NuminaMath orca_math + metamath (re-distributions of Orca-Math-200k / MetaMathQA). Not acted on (your decision).\n
