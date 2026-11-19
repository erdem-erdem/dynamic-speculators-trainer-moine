# v2 — refined, more varied subsets of the v1 pool (plan)

Status: **built 2026-11-19** (see `PROGRESS.md`). After the P3 gate the dedup rule changed: delete only copies (meaning + wording), demote near-copies; holdout 3K + 3K per domain. Current recipe: `config_v2.yaml`. Progress is tracked in `PROGRESS.md` (living).
v1 record: `../v1/PHASES.md`.

## Goal

From the v1 curated pool (1,981,518 rows), build **refined subsets** with higher quality and more variety in topic,
source, format, length and difficulty. Quantity is not the goal; the pool already has enough rows.

## Constraints (from you)

- **The v1 pool and v1 exports stay unchanged.** v2 adds feature files beside the pool and new exports beside v1's.
- No new sources. No judge LLMs. Lightweight methods only; one embedding pass is the only GPU step (GPU 0).
- Benchmark-overlap control: cheap and fast.
- No GPU job other than the embedding pass; no edits outside `new_training_resources/`; commit locally, never push.

## Target sizes for the refined pool

| Domain | v1 pool | v2 target | Notes |
|---|---:|---:|---|
| general_chat | 204,788 | ~same, minus low quality | drop Magpie `input_quality = poor`, semantic dups |
| math | 497,031 | **350–400K** | cap orca_math and templated openings; spread over clusters / question types |
| coding | 282,382 | **230–250K; ~200K if redundancy is high** | the measured semantic-dup rate decides |
| science | 269,711 | strict (138,204) + reserve at **half the v1 share (≈16 % instead of 32 %)** | science/math stays in science (your decision) |
| persona_roleplay | 183,171 | **166K** | remove redundancy first, keep 166K |
| formal: sql | 82,795 | unchanged | |
| formal: lean | 94,884 | unchanged | |
| formal: tikz | 366,756 | **~85–95K** (about Lean / SQL level) | cluster-spread, balanced by `source` |

Mixes such as a refined 1M are then drawn from this refined pool by the same `s4_assemble.py`.

## Embedding model

| Model | Org | Size | Context | Licence | Why / why not |
|---|---|---:|---:|---|---|
| **Qwen3-Embedding-0.6B** (recommended) | Alibaba Qwen | 0.6B | 32K | Apache-2.0 | Best-supported English MTEB v2 result under 1B (~70.5); instruction-aware; dims can be cut (MRL) to 256 for storage; runs in the existing `.venv-vllm` (vLLM 0.31) or plain transformers |
| EmbeddingGemma-300M | Google | 0.3B | 2K | Gemma terms | ~69.7 English v2; fastest of the strong ones; a little weaker, more restrictive licence |
| llama-nemotron-embed-1b-v2 | NVIDIA | 1B | 8K | NVIDIA Open Model + Llama 3.2 | retrieval-tuned; two licences; no clear advantage here |
| granite-embedding-english-r2 | IBM | 0.15B | 8K | Apache-2.0 | very fast fallback if speed matters; weaker on semantic similarity |

Qwen3-Embedding-4B / 8B score higher but are over the 2B limit. Scores come from secondary sources and differ by
MTEB version; the choice rests on the gap between the models and their licences, not on exact numbers.

**Use:** embed the user prompt (for role-play: the user question, and the character profile separately), truncate
to 512 tokens, L2-normalise, keep 256 dims as float16 (~1 GB for 2M rows). Estimated time: under 1 hour on GPU 0.

## Phases

Each phase writes files under `data/processed/v2/` (never into `pool/`), logs counts to `logs/v2_*.log`, and can be
resumed. Code goes to `scripts/v2/`.

### P1. Cheap features, CPU (`scripts/v2/p1_features.py` → `v2/features/{domain}/{sub}.parquet`)

One row per pool `id`:
- **Source labels flattened from `meta`:** Magpie `input_quality`, `difficulty`, `min_neighbor_distance`; KodCode
  `gpt_pass_percentage`, `gpt_difficulty`, `benchmark_similarity`, `style`; NuminaMath `source`, `question_type`,
  `synthetic`; Magicoder `lang`; SQL `sql_complexity`, `question_style`; TikZ `source`, caption length; OpenCharacter
  `question_id`, `character_id`; Lean `tags`; science `_tier`.
- **Text features:** prompt-token band; LaTeX / code block / list / table markers; question vs instruction
  phrasing; opening phrase (first 6 words, normalised) and how often it occurs in its sub-domain (template detector).

### P2. Embeddings, GPU 0 (`scripts/v2/p2_embed.py` → `v2/emb/{domain}/{sub}.npy` + id index)

- Qwen3-Embedding-0.6B with vLLM (pooling) or transformers (last-token pooling), batch by length.
- Smoke test on 1,000 rows first: check throughput and that near-identical prompts score close to 1.

### P3. Same-meaning dedup and clusters, GPU (`scripts/v2/p3_semantic.py`)

- **Same-meaning groups:** exact cosine kNN in torch on GPU, within each domain (largest block 367K × 367K is fine in
  chunks). Pairs above a threshold are joined (union-find); in each group the best row by quality signals is kept.
- **Threshold chosen from samples:** show you 20 pairs each at cosine 0.90 / 0.93 / 0.95 / 0.97 per domain and pick
  the threshold per domain from them.
- **Clusters:** spherical k-means in torch, per sub-domain; k ≈ √n (≈ 100–600 per sub-domain). Output `_sem_group`,
  `_sem_keep`, `_cluster_v2`, distance to the cluster centre.
- **Report:** semantic-dup rate per sub-domain (this decides coding 200K vs 250K), cluster size distribution, and
  the 10 largest clusters' sample prompts (shows crowded topics).

### P4. Benchmark overlap, CPU, minutes (`scripts/v2/p4_bench.py` → `v2/bench_hits.parquet`)

- **Decided (2026-11-19):** the old in-distribution tests (Nemotron trajectory validation subsets) are retired; the
  in-distribution val/test now come from v2 itself. Only the **OOD tests** must stay clean.
- OOD prompts, as used in the repo (`src/speculators/generator/ood_set.py`,
  `src/speculators/generator/serving/external_validation.py`): `RedHatAI/speculator_benchmarks` @ `2ae86aff`.
  The OOD set (`output/dflash-lora/ood-v1..v3`) uses **HumanEval, math_reasoning, summarization**; external
  validation adds **qa, question (= MT-Bench / writing), rag, tool_call, translation**. Check all 8 files.
- Extra checks you named: **GSM8K** (`openai/gsm8k`, test split; already in the HF cache) and MT-Bench (covered by
  `question`).
- Match: the v1 MinHash index (Jaccard ≥ 0.5) + exact 13-word shingles; KodCode `benchmark_similarity` as a second
  check. Rows are **flagged** (`_bench_hit`), then excluded from every v2 export.

### P5. Refined recipe and sampler (`config.yaml: refined` + `s4_assemble.py --pool refined`)

Selection per sub-domain, in order:
1. **Hard filters:** `_bench_hit`; not `_sem_keep`; Magpie `input_quality = poor`; TikZ empty / very short caption.
2. **Caps:** NuminaMath `orca_math` share; repeated opening phrases (max share per opener); role-play ≤ 1 character per
   question where the quota allows, fewer near-identical profiles; coding: favour languages other than Python and the
   middle range of KodCode pass rate (100 % pass often trivial).
3. **Spread:** round-robin over `_cluster_v2`, ordered by a light quality score from P1 labels; secondary balance
   over prompt-length band, format and difficulty.
4. **Science reserve:** reserve rows taken only from clusters the strict rows cover thinly, up to half the v1 share.

Output: `data/processed/v2/refined_pool.parquet` (ids + selection reason) and exports `data/final/refined_pool/`,
`data/final/refined_1m/` (equal domains, as v1 `default`).

**Holdout (decided 2026-11-19): new validation / test drawn from the refined pool.** Nothing has been trained or
tested on v1, so comparability with v1 is not needed. Same rules as v1 (2K + 2K per domain, per sub-domain for
formal; SQL split by database, role-play by question group), plus: whole same-meaning groups (P3) go to one split,
and val / test are spread across clusters like train. Written to `data/processed/v2/holdout.parquet`; the v1 holdout
file is left in place.

### P6. Report and dashboard (`scripts/v2/p6_report.py` → `v2/REPORT.md`, `audit/v2/`)

- v1 vs v2 per domain: rows, cluster coverage (clusters touched, largest-cluster share), source / language /
  difficulty / length / format mix, dup and benchmark removals.
- Update the dashboard (or add a v2 page) once the numbers are final.

## Open decisions (yours)

Decided 2026-11-19: Qwen3-Embedding-0.6B; new holdout from v2; overlap check against the OOD sets + GSM8K.

Still open:
1. Semantic-dup threshold per domain — decided from the P3 samples.
2. Coding final size — 200K or 230–250K, decided from the P3 dup rate.
