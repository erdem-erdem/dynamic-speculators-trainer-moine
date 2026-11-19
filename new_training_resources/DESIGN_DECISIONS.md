# Design decisions — 6-domain English prompt dataset

Short, reviewable list of every design decision, why it was made, and **where to change it**. Each item names the
config key or script; change it there and rerun from the stage named in brackets. Full evidence (counts, inspected
fields, rejected alternatives) is in `DECISIONS.md`; measured numbers are in `REPORT.md`.

Stages: `[s2]` build · `[s3c]` clean · `[s3d]` dedup · `[s4]` holdout/assembly. Rerunning a stage needs `--force` on it
and on every later stage (later stages skip existing outputs). Deleting `data/processed/holdout.parquet` re-draws val/test.

**Full end-to-end documentation of the released dataset (sources, per-domain handling, every filter and decision, figures): `release/README.md`** — also the card of the private Hub dataset `erdem-erdem/dyn-spec-train-1.4M`. v1 phase-by-phase record: `v1/PHASES.md`. v2 refined subsets (in progress): `v2/PLAN.md`, `v2/PROGRESS.md`.

## At a glance (2026-11-18)

Visual overview (dashboard artifact): https://claude.ai/artifact/AHWfdZzLbGaL5d3SZEmoUV — data behind it in `audit/dashboard/` (`scripts/s5_dashboard_data.py`).



| | rows |
|---|---:|
| Raw source rows read (11 sources) | 6,390,825 |
| After source-specific filters (stage 2) | 2,069,079 |
| After cleaning: script filter, quality, safety, short-answer rules (stage 3) | 2,028,284 |
| **Curated pool** after exact + near-dup dedup | **1,981,518** |
| Fixed holdout (validation 16,000 + test 16,000) | 32,000 |
| **`data/final/default`** (~1M, equal domains) | **1,000,000** = 968,000 train + 16,000 val + 16,000 test |
| `data/final/default_x0.5` (500K variant) | 500,001 |
| `data/final/full_pool` (every eligible row, Parquet only) | 1,961,864 |

Curated pool per domain: general_chat 204,788 · math 497,031 · coding 282,382 · science 269,711 ·
persona_roleplay 183,171 · formal_structured 544,435 (sql 82,795 · lean 94,884 · tikz 366,756).
Every domain reached its quota in the 1M and 500K mixes. Cross-split near-duplicates: 0.

## How the dataset was built (process)

1. **Research brief and inspection.** Started from `PROMPT_DATASET_GUIDE.md`. Downloaded all sources at pinned
   revisions into `data/raw/` (none gated), printed schema / samples / value distributions for each
   (`logs/inspect/`), and recorded every VERIFY item in `DECISIONS.md`. Computed the Magpie category distribution first
   (`audit/magpie_category_distribution.csv`).
2. **Blockers raised and decided with you.** Stage 1 showed four domains could not be filled as the guide specified
   (Magpie 35% cap, OpenCharacter size, science after short-answer rules, DaTikZ-v3 captions). You chose the fixes in
   section B. While inspecting, KodCode lineage was traced through `metadata.seed_ids` (Magpie-seeded subsets dropped),
   and DaTikZ-V4 was found and adopted.
3. **Per-source builders (stage 2, `scripts/s2_build.py`).** One function per source: source-specific filters,
   diversity caps (per character / question / database / seed), the SQL / Lean / TikZ templates, and a common output
   schema. Every filter logs its row count (funnels in `REPORT.md` §2).
4. **Cleaning (stage 3, `scripts/s3_clean.py`).** fastText language-ID was tried first; it mis-scored technical
   English, so (your decision) it was replaced by a script filter. Then quality bounds (5–6,000 Qwen3 tokens),
   a harmful-intent filter, and the evidence-based short-answer rules E1/E2/E3, with 50-row audit samples per rule and
   source in `audit/`. The audits were read and four rules were tightened (C19). Science E3 failures became a reserve.
5. **Dedup (stage 3b, `scripts/s3_dedup.py`).** Exact (prompt and meaningful text) and MinHash-LSH near-dup
   (Jaccard ≥ 0.8, word 5-grams) within and across domains; loose clusters (≥ 0.5) give a diversity rank. When the
   role-play pool came out below quota, its per-character cap was raised from 9 to 12 and the stage rerun.
6. **Holdout and assembly (stage 4, `scripts/s4_assemble.py`).** A fixed validation/test holdout (2K + 2K per
   domain; per sub-domain for formal), group-aware for SQL (db) and role-play (question cluster), then capped,
   diversity-first sampling of train for each mix, a final MinHash leak check, and a stratified `sample_order`.
7. **Reporting (stage 5).** `REPORT.md` (counts, funnels, rule removals, dedup, token stats, label distributions,
   prefix check), `prompt_templates.md` (templates + 5 rendered examples each), `audit/dataset_summary.json`.

All of it runs from one `config.yaml` (quotas, thresholds, regexes, templates, caps, mixes, seed 1234) on the repo
`.venv` (unchanged; backup `../.venv-backup-18.11.2026`) plus 5 small packages in `.venv-curation/lib`.
Every stage is resumable.

## A. What the dataset is

| Domain | Sub-domains | Source(s) |
|---|---|---|
| general_chat | 8 Magpie task categories + `tulu_persona_if` | Magpie-Llama-3.1-Pro 300K + 500K-Filtered, tulu-3-sft-personas-instruction-following |
| math | 8 NuminaMath problem types | NuminaMath-1.5 (verifiable word problems) |
| coding | `magicoder`, `kodcode`, `tulu_personas_code` | Magicoder-OSS-Instruct-75K, KodCode-V1 (9 subsets), tulu-3-sft-personas-code |
| science | 6 subjects + capped `math` | TextbookReasoning |
| persona_roleplay | `opencharacter` | OpenCharacter Synthetic-Dialogue |
| formal_structured | `sql`, `lean`, `tikz` (equal thirds) | SynSQL-2.5M, Lean Workbook (+Plus), **DaTikZ-V4** |

The **curated pool** (`data/processed/pool/`) holds every row that survived all filters and dedup. `data/final/<name>/`
holds assembled datasets (train/validation/test, Parquet + JSONL, `manifest.json`).

## B. Decisions you made (2026-11-18)

| # | Decision | Change at |
|---|---|---|
| B1 | Magpie: 300K + 500K-Filtered; category cap 50% (guide said 35%) | `domains.general_chat.caps` [s4] |
| B2 | tulu personas-IF goes to general_chat as `tulu_persona_if` (not role-play: it has no persona in the prompt) | `build.tulu_personas_if` [s2] |
| B3 | Role-play: ≤ 2 characters per question, ≤ 12 pairs per character (9 at first; raised when the deduped pool was 158.9K < 166.7K), split by question cluster | `build.opencharacter`, `dedup.max_per_cluster` [s2] |
| B4 | Science: E3-only failures kept as reserve, used only to fill the gap to quota | `clean.e3_to_reserve_units`, `clean.science_reserve_open` [s3c] |
| B5 | TikZ: DaTikZ-V4 only (VLM description as content), no `synthetic` source | `build.datikz_v4` [s2] |
| B6 | No language-ID; script filter instead (drop CJK / Arabic / Indic / Hebrew / Thai / Hangul; drop rows mostly Greek/Cyrillic) | `clean.script_filter`, `clean.max_foreign_letter_share` [s3c] |
| B7 | Cheap per-source diversity levers; full curated pool first, then stratified, variety-maximizing pulls | see C, D |

## C. Decisions I made (please review)

| # | Decision | Why | Change at |
|---|---|---|---|
| C1 | KodCode: drop subsets Filter, Prefill (Magpie-seeded) and Evol | `metadata.seed_ids` shows Magpie seeds; Evol = possible CodeAlpaca lineage | `build.kodcode.drop_subsets` [s2] |
| C2 | KodCode: one style per seed (instruct / complete / online_judge are rewrites of one question) | avoids 2–3 near-copies of each problem | `build.kodcode.one_style_per_seed` [s2] |
| C3 | Magpie: drop `llama_guard_2` unsafe, `repeat_count > 0`; rows with `min_neighbor_distance < 0.10` low priority | safety, diversity | `build.magpie` [s2] |
| C4 | NuminaMath: drop letter answers (hidden MCQ), missing-figure references, one-step arithmetic, problems < 40 chars | §5.2 | `build.numinamath` [s2] |
| C5 | Role-play system message = one-line role-play instruction + verbatim profile | makes the model answer in character; the guide said system = profile only | `build.opencharacter.system_prefix` (set `""` to remove) [s2] |
| C6 | OpenCharacter code questions removed (tight regex, 1.8%) | overlap with coding domain | `build.opencharacter.code_question_regex` [s2] |
| C7 | Harmful-intent regex on chat/code units | OpenCharacter has e.g. "best time to rob a store" | `clean.safety_regex`, `clean.safety_units` [s3c] |
| C8 | SQL: ≤ 5 rows per db, round-robin over question style; trivial SQL ≤ 10%; any complexity ≤ 45%; val/test dbs disjoint from train | schema diversity, no schema leakage | `build.synsql`, `domains.formal_structured.sub_caps`, `holdout.group_split_units` [s2/s4] |
| C9 | SQL / Lean / TikZ: 3 template variants each (plan → artifact → explanation), `template_id = hash(id) % 3` | §6 | `templates` [s2] |
| C10 | Lean: dedup theorem statements after normalizing the theorem name; informal text included as "Original informal text (for reference)" | 25% of statements were duplicates; informal text is sometimes forum chatter | `build.lean_workbook` [s2] |
| C11 | TikZ: any source (arxiv / tex / github) ≤ 45% of the sub-domain; code ≥ 150 tokens; description ≥ 25 words | arxiv would be 70% | `domains.formal_structured.sub_caps.tikz`, `build.datikz_v4` [s2/s4] |
| C12 | Multiple choice = ≥ 3 short option lines or inline (A)(B)(C) | the guide's single "A)" pattern removes multi-part long questions | `clean.E2`, `clean.E2_option_lines_min` [s3c] |
| C13 | Near-dup on the meaningful part: question (persona, SQL), description (TikZ), formal statement (Lean; informal text for cross-domain vs math) | schemas / profiles would make everything look alike | `s2_build.py` `_dedup_text` [s2] |
| C14 | Cross-domain duplicates kept in the scarcer domain: formal > persona > science > coding > general_chat > math | math has the largest surplus | `dedup.cross_domain_keep_priority` [s3d] |
| C15 | Diversity-first sampling: loose clusters (Jaccard ≥ 0.5) → one row per near-topic before any second | maximizes variety at any size | `dedup.diversity_threshold` [s3d] |
| C16 | Fixed holdout: 2K val + 2K test per domain (per sub-domain for formal), drawn once, shared by all mixes and scales | comparable evaluation across mixes | `holdout` [s4] |
| C17 | Coding default: Magicoder 70K, tulu-code 22K, KodCode the rest; any source ≤ 50%; python ≤ 85% | §5.3; scaled proportionally for smaller pulls | `domains.coding` [s4] |
| C18 | Row id = `{domain}-{sub_domain}-{source_key}-{row}` | Magpie 300K/500K row numbers collide | `s2_build.finalize` [s2] |
| C19 | Audit-driven rule fixes: coding units use E3 only (E1/E2 matched program I/O specs such as "print YES/NO"); math skips the "How many …?" factoid rule; tulu-IF skips "options:"; "pick one of" and "≤ N words" patterns narrowed | audits showed long-answer prompts being removed (guide §7 asks to tighten and rerun) | `clean.short_answer_units`, `clean.rule_skip`, `clean.E1` [s3c] |
| C20 | Science reserve is used: 110.8K strict + 25.8K tier-1 + 26.1K tier-2 rows in the 1M train split (32% reserve) | your decision B4; strict rows alone cannot fill 162.7K under the subject caps | `domains.science.caps`, `--max-tier 0` to exclude [s4] |
| C21 | SQL holdout takes whole databases, so ~16K pool rows sharing a db with val/test cannot be used for train (62.8K SQL train rows available) | no schema leakage into evaluation | `holdout.group_split_units` [s4] |

## D. How to pull a dataset

All pulls come from the curated pool; validation/test are always prefixes of the fixed holdout.

```bash
cd new_training_resources
./run.sh scripts/s4_assemble.py --mix default                          # ~1M, equal domains (default)
./run.sh scripts/s4_assemble.py --mix default --scale 0.5              # 500K variant
./run.sh scripts/s4_assemble.py --mix default --rows math=300000,persona_roleplay=50000 --name more_math
./run.sh scripts/s4_assemble.py --mix default --only --rows math=20000,coding=20000 --val-rows 500 --test-rows 500 --name small_mc
./run.sh scripts/s4_assemble.py --mix default --only --sub formal_structured.sql=30000 --name sql_only
./run.sh scripts/s4_assemble.py --mix default --query "prompt_tokens <= 2048" --max-tier 0 --name short_prompts
./run.sh scripts/s4_assemble.py --mix default --full --name full_pool  # everything, no sampling
./run.sh scripts/s5_report.py --name more_math                         # REPORT.md for any pull
```

- `--rows d=N`: train rows per domain. `--only`: other domains get 0. `--sub d.s=N`: fixed rows for a sub-domain
  (the rest of the domain is shared by the others).
- `--query`: any pandas condition on the pool columns (`prompt_tokens`, `sub_domain`, `source_dataset`,
  `per_prompt_content_type`, `source_response_tokens`, `_source`, `_tier`, …).
- `--max-tier 0`: no reserve / low-priority rows (science E3 reserve, Magpie near-neighbours).
- Named mixes live in `config.yaml: mixes` (`total_rows` incl. holdout, or `train_rows`).
- Inside a domain the sampler keeps the caps of section C (relaxing them only if short) and takes rows in
  diversity-first order; `sample_order` makes every prefix of a domain stratified by sub-domain.

## E. Known limitations

- No generation: response length is not measured. Long answers rely on the short-answer rules (§7) and templates (§6).
- Role-play: 44% of rows are a second character answering a question that already appears (cap of 2 per question).
- Science: 32% of the 1M science train rows come from the E3 reserve (short reference answer, no explicit open-ended cue).
- DaTikZ-V4 descriptions are VLM-generated and can be imprecise.
- Contamination check against Nemotron / CodeAlpaca prompt sets was skipped (no local copies; guide §9 step 8).
