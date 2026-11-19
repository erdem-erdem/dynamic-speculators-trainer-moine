# v1 — how the dataset was built, phase by phase (completed 2026-11-18)

Frozen record of the v1 pipeline. v1 outputs are **kept unchanged**; v2 (`../v2/`) only adds files beside them.
The v1 documents stay at the folder root so existing links keep working:

| File | What it holds |
|---|---|
| `../DESIGN_DECISIONS.md` | User-facing decisions (B1–B7 yours, C1–C21 mine), each with its config key |
| `../DECISIONS.md` | Evidence: VERIFY results per source, deviations 1–23, user decisions D1–D7 |
| `../REPORT.md` | Measured counts, funnels per source, dedup, token stats, `sample_order` prefix check |
| `../prompt_templates.md` | SQL / Lean / TikZ templates + rendered examples, role-play system message |
| `../audit/` | Short-answer rule audits, script scan, dedup examples, `dataset_summary.json`, dashboard CSVs |
| Dashboard | https://claude.ai/artifact/AHWfdZzLbGaL5d3SZEmoUV |

All commands run from `new_training_resources/` with `./run.sh` (repo `.venv`, unchanged, + extras in
`.venv-curation/lib`). Every stage skips outputs that exist unless `--force`.

## Phase 1 — gather and inspect

- **Do:** download 11 sources at pinned revisions; print schemas, samples, value distributions; record every VERIFY item.
- **Run:** `s1_download.py` → `data/raw/` · `s1_inspect.py` → `logs/inspect/` · `s1_magpie_distribution.py` ·
  `s1_synsql_to_parquet.py`
- **Decided here (with you):** Magpie cap 50 %, OpenCharacter group split + raised caps, science reserve, DaTikZ-V4
  instead of v3, tulu personas-IF as a general_chat sub-domain; KodCode Magpie-seeded subsets dropped.

## Phase 2 — per-source build (`s2_build.py` → `data/processed/stage2/`)

- One builder per source: source filters, within-source diversity caps (per character / question / database / seed),
  SQL / Lean / TikZ prompt templates (3 phrasings each), common schema (`domain`, `sub_domain`, `messages`, `meta`, …).
- 6,390,825 raw rows → **2,069,079**.

## Phase 3a — clean (`s3_clean.py` → `stage3/` + `audit/`)

- Script filter (drop Indic / Arabic / CJK; drop rows mostly Greek / Cyrillic / diacritics) — replaced fastText LID,
  which mis-scored technical English.
- Token bounds 5–6,000 (Qwen3 tokenizer), harmful-intent regex, short-answer rules E1 / E2 / E3 with 50-row audits;
  four rules tightened after reading the audits. Science E3 failures kept as reserve tiers 1 / 2.
- → **2,028,284**.

## Phase 3b — dedup and diversity rank (`s3_dedup.py` → `data/processed/pool/{domain}/{sub}.parquet`)

- Exact (prompt, meaningful text) + MinHash-LSH near-dup (word 5-grams, Jaccard ≥ 0.8) within and across domains;
  loose clusters (≥ 0.5) give `_div_rank`. Role-play per-character cap raised 9 → 12 when its pool fell below quota.
- → **curated pool 1,981,518**.

## Phase 4 — holdout and assembly (`s4_assemble.py` → `data/final/{name}/`)

- Fixed holdout `data/processed/holdout.parquet`: 2K val + 2K test per domain (per sub-domain for formal); SQL split
  by database, role-play by question cluster. Shared by every mix.
- Capped, diversity-first sampler; MinHash leak check across splits; stratified `sample_order`.
- Exports: `default` 1,000,000 · `default_x0.5` 500,001 · `full_pool` 1,961,864. Cross-split near-dups: 0.

## Phase 5 — report (`s5_report.py`, `s5_summary.py`, `s5_dashboard_data.py`)

- `REPORT.md`, `prompt_templates.md`, `audit/dataset_summary.json`, `audit/dashboard/*.csv`, dashboard artifact.

## v1 funnel per source

| Source | Domain | Raw | After build | After clean | In 1M |
|---|---|---:|---:|---:|---:|
| Magpie 300K + 500K | general_chat | 800,000 | 186,932 | 177,850 | 144,646 |
| Tulu personas-IF | general_chat | 29,980 | 28,642 | 26,956 | 22,021 |
| NuminaMath-1.5 | math | 896,215 | 532,875 | 529,592 | 166,667 |
| Magicoder-OSS | coding | 75,197 | 75,197 | 74,823 | 71,346 |
| KodCode-V1 | coding | 484,097 | 172,837 | 172,681 | 72,667 |
| Tulu personas-code | coding | 34,999 | 34,999 | 34,944 | 22,654 |
| TextbookReasoning | science | 651,840 | 287,126 | 270,824 | 166,667 |
| OpenCharacter | persona_roleplay | 306,140 | 192,844 | 183,195 | 166,666 |
| SynSQL-2.5M | formal_structured | 2,544,390 | 82,862 | 82,795 | 55,566 |
| Lean Workbook | formal_structured | 140,214 | 105,045 | 105,045 | 55,550 |
| DaTikZ-V4 | formal_structured | 427,753 | 369,720 | 369,579 | 55,550 |

## v1 curated pool per domain

general_chat 204,788 · math 497,031 · coding 282,382 · science 269,711 · persona_roleplay 183,171 ·
formal_structured 544,435 (sql 82,795 · lean 94,884 · tikz 366,756).

## What v1 does not do (addressed in v2)

- Diversity is measured by wording (MinHash), not meaning; rewordings survive.
- Source quality labels (Magpie `input_quality`, KodCode `gpt_pass_percentage`, …) are mostly unused.
- No overlap check against evaluation benchmarks.
- Domain sizes in the pool follow source sizes (formal 27 %, TikZ alone 18.5 %), not need.
