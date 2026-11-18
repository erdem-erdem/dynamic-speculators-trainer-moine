# Design decisions — 6-domain English prompt dataset

Short, reviewable list of every design decision, why it was made, and **where to change it**. Each item names the
config key or script; change it there and rerun from the stage named in brackets. Full evidence (counts, inspected
fields, rejected alternatives) is in `DECISIONS.md`; measured numbers are in `REPORT.md`.

Stages: `[s2]` build · `[s3c]` clean · `[s3d]` dedup · `[s4]` holdout/assembly. Rerunning a stage needs `--force` on it
and on every later stage (later stages skip existing outputs). Deleting `data/processed/holdout.parquet` re-draws val/test.

__NUMBERS__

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
| B3 | Role-play: ≤ 9 pairs per character, ≤ 2 characters per question, split by question cluster | `build.opencharacter`, `dedup.max_per_cluster` [s2] |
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
- The role-play pool is close to its quota (each question appears with up to 2 characters).
- DaTikZ-V4 descriptions are VLM-generated and can be imprecise.
- Contamination check against Nemotron / CodeAlpaca prompt sets was skipped (no local copies; guide §9 step 8).
