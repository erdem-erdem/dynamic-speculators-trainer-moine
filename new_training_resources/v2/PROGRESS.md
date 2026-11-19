# v2 — progress (living)

Plan: `PLAN.md`. Update this file at every step: tick the box, add the measured numbers, add a log line.
Status keys: `[ ]` to do · `[~]` in progress · `[x]` done · `[!]` blocked / needs you.

## Resume point

**Waiting for approval of `PLAN.md` and the embedding model.** Nothing has run yet.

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

## Phase checklist

### P0. Setup
- [ ] Approve plan + embedding model
- [ ] Download the model (HF_HUB_OFFLINE=0 once), into the repo's HF cache
- [ ] Pick runtime: `.venv-vllm` (vLLM 0.31, read-only use) or `.venv` transformers; no package installs into either
- [ ] Commit the v2 docs

### P1. Cheap features (CPU)
- [ ] `scripts/v2/p1_features.py`, test on 1,000 rows
- [ ] Full run; counts per sub-domain logged
- [ ] Template-opener report (top openers per sub-domain)

### P2. Embeddings (GPU 0)
- [ ] Smoke test 1,000 rows: throughput, sanity pairs
- [ ] Full run (~2M rows); time and memory logged

### P3. Same-meaning dedup + clusters
- [ ] kNN within domain; pair samples at 0.90 / 0.93 / 0.95 / 0.97 → `audit/v2/semdup_samples/`
- [!] You pick thresholds per domain
- [ ] Groups + keep flags; dup rate per sub-domain
- [!] You pick coding size (200K vs 230–250K)
- [ ] k-means clusters; largest-cluster samples

### P4. Benchmark overlap
- [!] Confirm benchmark list
- [ ] Download benchmark prompts (small), match, flag; hits per benchmark and sub-domain

### P5. Refined recipe + exports
- [ ] `refined` section in `config.yaml`; sampler supports cluster round-robin + extra balance keys
- [ ] Test on 1,000 rows
- [ ] `refined_pool` export; `refined_1m` export; leak check
- [!] Holdout policy confirmed (keep v1 holdout)

### P6. Report
- [ ] `v2/REPORT.md` (v1 vs v2 tables)
- [ ] Dashboard updated
- [ ] Final commit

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
