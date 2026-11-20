## Appendix A — build history, decisions and reproduction (internal)

The sections above describe the final dataset as one process, as in the public dataset card. This appendix records
how it was reached: the versions built along the way, the decisions behind each change, and the exact commands.
It is the reference for writing the dataset-curation part of a paper.

### A.1 Versions

| Version | Date | What changed | Rows | Where |
|---|---|---|---:|---|
| v1 | 2026-11-18 | Steps 1–4 (sources, per-source build, cleaning, MinHash dedup), fixed 2K + 2K holdout, `default` 1M / `default_x0.5` / `full_pool` mixes | pool 1,981,518 | `data/final/{default,default_x0.5,full_pool}`, `v1/PHASES.md`, `REPORT.md`, `DECISIONS.md`, `DESIGN_DECISIONS.md` |
| v2 | 2026-11-19 | Semantic layer (Qwen3-Embedding-0.6B, kNN, k-means topics, copy vs near-copy with a wording check), OOD-benchmark decontamination, opener cap, quality score, per-domain targets, new 3K + 3K holdout | 1,394,128 | `data/final/refined_pool`, `v2/PLAN.md`, `v2/PROGRESS.md`, `v2/REPORT.md`; HF `erdem-erdem/dyn-spec-train-1.4M` (private) |
| v3 | 2026-11-20 | open-perfectblend decontamination: exact / punctuation-insensitive / near-identical copies removed in all domains; NuminaMath `orca_math` and `metamath` dropped; math copy rule also requires equal numbers; math ≥ 300K | 1,334,080 | `data/final/v3_refined_pool`, `v3/PROGRESS.md`, `audit/perfectblend/REPORT.md` |
| v4 | 2026-11-20 | Formal domain rebuilt: no near-copies, repeats removed, ≤ 3 SQL questions per database, category caps, 13 task types, SQL half full / half relevant-table schemas, composable templates; 45–50K rows per formal sub-domain | 1,231,092 | `data/final/v4_refined_pool`, `v4/PROGRESS.md`; HF `erdem-erdem/dyn-spec-train-1.4M-decontaminated` (private) |

### A.2 Decisions made with the dataset owner (chronological)

- **Domains and sources (v1).** Six domains; one clear source per kind of task; Magpie category cap 50 %;
  OpenCharacter split by question group; DaTikZ-V4 instead of v3; tulu personas-IF in general chat; KodCode subsets
  seeded from Magpie / Evol-Instruct dropped; science short-answer failures kept as a reserve.
- **Sizes (v2).** Science ≈ 180K at a natural count, strict rows first, reserve tier 1 only; role-play 166K is the
  maximum needed; math ≥ 350K (later ≥ 300K); coding ≈ 240K; TikZ trimmed to the size of SQL / Lean (later 45–50K).
- **Methods (v2).** No new sources; no judge LLMs; only lightweight methods (embeddings allowed); keep the full pool and
  build quality subsets of it. In narrow domains (Python, Lean) embeddings rate different problems as similar, so a
  duplicate must also share wording; natural (non-round) counts.
- **Evaluation data (v2).** Validation / test drawn from the new data (3K + 3K per domain; formal 1K + 1K per
  sub-domain); the old in-distribution tests are retired; only OOD benchmarks (RedHatAI/speculator_benchmarks, GSM8K
  test, MT-Bench) must stay clean.
- **Decontamination (v3).** Remove prompts that are exact, punctuation-insensitive exact or near-identical copies of
  open-perfectblend prompts; drop the near-100 %-copy NuminaMath sub-sources; keep "very similar" rows (rewrites).
- **Formal (v4).** No near-copies in formal (other domains unchanged); minimal repetition; variety in what the
  target model writes (task types, instruction styles); SQL half long context, half short; 45–50K per sub-domain;
  task mix 40 % original task, 60 % new task types; total ≈ 1.2M.

### A.3 Reproduction

All commands run from `new_training_resources/` with `./run.sh` (repo `.venv` plus extras in `.venv-curation/lib`).
Every stage skips outputs that exist unless `--force`. Configuration: `config.yaml` (v1), `v2/config_v2.yaml`,
`v3/config_v3.yaml` (merged over v2), `v4/config_v4.yaml` + `v4/formal_templates.yaml`. Seed 1234.

```bash
# steps 1-4 (sources, per-source build, cleaning, MinHash dedup) -> data/processed/pool/
./run.sh scripts/s1_download.py && ./run.sh scripts/s1_synsql_to_parquet.py
./run.sh scripts/s2_build.py && ./run.sh scripts/s3_clean.py && ./run.sh scripts/s3_dedup.py
# step 5.1 + step 6 signals (GPU 0)
./run.sh scripts/v2/p1_features.py
CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p2_embed.py
CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p3_semantic.py && ./run.sh scripts/v2/p3b_lexical.py
CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p4_bench.py
# step 5.2: open-perfectblend overlap (GPU 0) and its report
CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/perfectblend/pb_compare.py all && ./run.sh scripts/perfectblend/pb_report.py
# steps 6-7 and the split for all domains (v3 recipe), then the formal rebuild (step 8)
./run.sh scripts/v2/p5_refine.py --profile v3
./run.sh scripts/v4/formal_v4.py
# export, checks, release package, this document
./run.sh scripts/s4_assemble.py --profile v4 --mix refined_1m --full --skip-leak-check --no-jsonl --name v4_refined_pool
./run.sh scripts/v3/check_v3.py v4 > v4/check_v4.md
./run.sh scripts/release/build_release.py && ./run.sh scripts/release/figures.py
./run.sh scripts/release/make_curation_doc.py
```

### A.4 Numbers that changed between versions (for the record)

| Domain | v1 pool | v2 | v3 | v4 (final) |
|---|---:|---:|---:|---:|
| general_chat | 204,788 | 203,466 | 203,446 | 203,446 |
| math | 497,031 | 361,942 | 301,907 | 301,907 |
| coding | 282,382 | 240,029 | 240,029 | 240,029 |
| science | 269,711 | 180,001 | 180,008 | 180,008 |
| persona_roleplay | 183,171 | 166,000 | 166,000 | 166,000 |
| formal_structured | 544,435 | 242,690 | 242,690 | 139,702 |
| **total** | **1,981,518** | **1,394,128** | **1,334,080** | **1,231,092** |

open-perfectblend copies (exact + punctuation-insensitive + near-identical): v1 pool 149,436 (7.54 %), v2 82,249
(5.90 %), v3 / v4 0. Formal share of prompt tokens: v2 / v3 46 %, v4 31.1 % (SQL 33.9 % → 20.6 %).

### A.5 Where the evidence is

| Topic | File |
|---|---|
| per-source inspection, VERIFY items, deviations | `DECISIONS.md`, `logs/inspect/` |
| short-answer rule audits, script scan, dedup examples | `audit/` |
| semantic-layer audits (similarity vs wording, OOD hits) | `audit/v2/`, `v2/REPORT.md` |
| open-perfectblend overlap (tables, figures, examples) | `audit/perfectblend/` |
| v3 / v4 checks | `v3/check_v3.md`, `v4/check_v4.md`, `data/processed/v4/formal_stats.json` |
| prompt templates | `prompt_templates.md` (v1 SQL / Lean / TikZ, role-play), `v4/formal_templates.yaml` (final formal) |
