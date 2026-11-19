# DECISIONS — prompt dataset curation

Living record of VERIFY results (guide §16), deviations, and open questions. Newest status first.

## Status / resume point (2026-11-18)

- **v2 (refined subsets) started 2026-11-19:** plan `v2/PLAN.md`, progress `v2/PROGRESS.md`. v1 phase record: `v1/PHASES.md`. v1 outputs stay unchanged.

- **All stages done (2026-11-18).** Curated pool 1,981,518 rows; `data/final/default` = 1,000,000 (968K / 16K / 16K),
  `data/final/default_x0.5` = 500,001, `data/final/full_pool` = 1,961,864 (Parquet only). Zero cross-split near-dups.
  User-facing summary of decisions and the build process: `DESIGN_DECISIONS.md`. Numbers: `REPORT.md`,
  `audit/dataset_summary.json`.
- Note: `run.sh` sets `HF_HUB_OFFLINE=1` (tokenizer load from cache; ~35 s per process otherwise). For downloads run
  `HF_HUB_OFFLINE=0 ./run.sh scripts/s1_download.py`.
- Pipeline (all resumable; skip existing outputs unless `--force`), run from `new_training_resources/`:
  1. `./run.sh scripts/s1_download.py` · `./run.sh scripts/s1_inspect.py` · `./run.sh scripts/s1_magpie_distribution.py`
     · `./run.sh scripts/s1_synsql_to_parquet.py`
  2. `./run.sh scripts/s2_build.py` → `data/processed/stage2/{unit}.parquet`
  3. `./run.sh scripts/s3_clean.py` → `stage3/` + audits · `./run.sh scripts/s3_dedup.py` → `pool/{domain}/{sub}.parquet`
     · `./run.sh scripts/s3_script_scan.py` (report only)
  4. `./run.sh scripts/s4_assemble.py --mix default [--scale 0.5] [--rows d=N,...] [--sub d.s=N] [--name X]`
     → `data/final/{name}/`; first call creates the fixed holdout `data/processed/holdout.parquet`
  5. `./run.sh scripts/s5_report.py --name default` → `REPORT.md`, `prompt_templates.md`
- Logs in `logs/`. Long jobs run with `nohup` into `logs/*.log`.

Visual overview (dashboard artifact): https://claude.ai/artifact/AHWfdZzLbGaL5d3SZEmoUV — data behind it in `audit/dashboard/` (`scripts/s5_dashboard_data.py`).

## Environment

- Runs on the repo's `.venv` (Python 3.12; datasets 5.0.1, pyarrow 26.0.1, pandas 3.1.1, transformers 5.16.1),
  **unchanged**. Extras not in `.venv` (`fasttext-wheel`, `datasketch` 2.0.0, `scipy` 1.18.1, `tabulate`) are installed
  with `pip --no-deps --target new_training_resources/.venv-curation/lib` and added via `PYTHONPATH` in `run.sh`.
- Backup of `.venv` before use: `../.venv-backup-18.11.2026` (copy, `cp -a`).
- HF caches under `.hf_cache/`; raw files downloaded with `snapshot_download(local_dir=data/raw/{key})` at pinned
  revisions (in `inventory.json`). No EBUSY problems on BeeGFS so far.

## Gating (guide §16)

None of the sources is gated or private (checked with `HfApi.dataset_info`, 2026-11-18). Login works (`erdem-erdem`).

## VERIFY results

### Magpie 300K-Filtered (`Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered` @ 1a982eea)
- 300,000 rows. Fields confirmed: `instruction`, `response`, `task_category`, `other_task_category`, `difficulty`,
  `input_quality`, `llama_guard_2`, `instruction_length`, `response_length` (**characters**, not tokens), `language`
  (57 codes; EN = 297,158), `min_neighbor_distance`, `repeat_count`.
- `task_category` names match the guide exactly (11 classes + 115 nulls). `input_quality` has only `good` (298,528) and
  `excellent` (1,472): the "drop lowest quality class" step removes nothing (already filtered upstream).
- Distribution: `audit/magpie_category_distribution.csv`. After dropping Math / Coding & Debugging / Role playing:
  **156,729 rows** (Information seeking 71,738 = 45.8%).
- **Fallback triggers (§5.1): (a) FIRES** (156.7K < 185K before any further filter). (b) Information seeking is 45.8% —
  not > 60%, but see below.
- 500K-Filtered (@ d73d7ee7): after the drop 172,629 rows, of which **40,228 are new vs 300K** (exact normalized
  prompt text). Union ≈ 196,957 before language/short-answer/dedup; Information seeking ≈ 99K = 50%.
- **Consequence:** with Information seeking capped at 35%, the max domain size is ≈ 97,966 / 0.65 ≈ **151K** even
  before further filters → general_chat cannot reach 167K with 300K+500K under the 35% cap. → open question Q1.
- Other Magpie releases exist and are ungated (e.g. `Magpie-Llama-3.3-Pro-500K-Filtered`,
  `Magpie-Qwen2.5-Pro-300K-Filtered`, `Magpie-Gemma2-Pro-200K-Filtered`, `Magpie-Llama-3.1-Pro-1M-v0.1` (unfiltered)).

### NuminaMath-1.5 (`AI-MO/NuminaMath-1.5` @ 1b05109f)
- 896,215 rows. Columns: `problem`, `solution`, `answer`, `problem_type`, `question_type`, `problem_is_valid`,
  `solution_is_valid`, `source`, `synthetic`.
- `question_type`: math-word-problem 631,522 / MCQ 146,449 / proof 110,998 / other 2,030 / NaN 5,216.
- Validity flags are strings: `Yes` / `Incomplete` / `More than one problem` / `Not a problem` / `Problem not solved` /
  `Not matched with problem`.
- `answer`: `proof` 81K, empty 55K, `notfound` 11K. word-problem ∧ both valid = 584,752; ∧ concrete answer = **549,278**.
- Observation: many "math-word-problem" rows have single-letter answers (`A`–`D`, `\text{B}`) → hidden MCQ; plan to
  drop under E2 (log count).
- 9 `problem_type` values (Algebra 56% of the pool). Source shares in pool: orca_math 26.8%, cn_k12 25.9%,
  synthetic_math 25.6% → the 25% source cap binds slightly; pool is large, no shortfall expected.

### Coding
- **Magicoder-OSS-Instruct-75K** (@ 5f839b1f): 75,197 rows; `problem`, `solution`, `seed`, `lang`
  (python 38,284; 8 other languages ~4.5K each). File: `data-oss_instruct-decontaminated.jsonl`.
- **KodCode-V1** (@ 97d81f06): 484,097 train rows (+ `use_with_caution` file, **not used**). Prompt field: `question`.
  `subset` (12), `style` (instruct / complete / online_judge — the same seed question appears in several styles),
  `gpt_difficulty` (easy/medium/hard).
  - Lineage from `metadata.seed_ids`: **Filter** (76,676) seeds are `Meta-Llama-3.1-70B-Instruct_N` = Magpie →
    **drop**. **Prefill** (42,708) seeds are `magpie_prefill_N` = Magpie → **drop**. **Evol** (13,170) → **drop**
    (Evol-derived; guide §5.3b). Kept: Taco, Code_Contests, Codeforces, Leetcode, Docs, Data_Structure, Algorithm,
    Apps, Package ≈ **351.5K** rows.
- **tulu-3-sft-personas-code** (@ 1412abe8): 34,999 rows; `id`, `prompt`, `messages`.

### TextbookReasoning (`MegaScience/TextbookReasoning` @ ca7ecbec)
- 651,840 rows. Columns: `question`, `answer` (long stored response), `reference_answer` (short), `subject`.
- Subjects: math 424,714 / medicine 81,638 / biology 52,850 / physics 41,443 / chemistry 32,157 / cs 17,742 /
  economics 1,296. Non-math = 227,126.
- Rough prototype of E1–E3 (not final): ~45% of non-math rows would go (mostly E3: 61.5% of reference answers are
  ≤ ~25 tokens). Kept ≈ medicine 47.9K, biology 33.0K, physics 19.6K, chemistry 12.8K, cs 11.0K, economics 0.7K.
  Under the 25% cap + math ≤ 5% → ≈ 127K; with §11 fallbacks (35% cap, math ≤ 10%) ≈ 140K. → open question Q3.

### OpenCharacter (`xywang1/OpenCharacter` @ 506769ad)
- Config `Synthetic-Dialogue` = `synthetic_dialogue.jsonl`: **306,140 rows**; `question`, `question_source`
  (Alpaca 152,974 / PH-Instruct 149,944 / LIMA 3,222), `character_id`, `persona` (1-line), `character` (full
  profile), `character_answer`. Profiles also in `synthetic_character.jsonl` (20,000).
- 19,984 characters, median 15 pairs each. **102,016 unique questions**, each answered by ~3 characters.
- **Shortfall:** 1–3 pairs/character → ≤ 60K; 5/char (fallback) → ≤ 100K; distinct user turns ≤ 102K. Plus
  tulu personas-IF (~30K) → ≤ ~130K. Cannot reach 167K. → open question Q2.

### SynSQL-2.5M (`seeklhy/SynSQL-2.5M` @ cca2c84c)
- `data.json` records: `db_id`, `sql_complexity`, `question_style`, `question`, `external_knowledge`, `cot`, `sql`.
  Schemas in `tables.json` (`db_id`, `ddls` list of CREATE TABLE statements with column comments).
  `databases.zip` not downloaded (not needed). Converted once to `data/raw/synsql/data.parquet` / `tables.parquet`.
- 2,544,390 rows, 16,583 dbs (rows/db mean 153, min 1, max 236). `sql_complexity`: Complex 874,369 / Moderate
  774,897 / Highly Complex 649,523 / Simple 245,601. `question_style` (9, ~283K each): Formal, Descriptive, Concise,
  Colloquial, Metaphorical, Imperative, Interrogative, Vague, Multi-turn Dialogue. `external_knowledge` non-empty 22.1%.
- Trivial SQL (no JOIN / CTE / UNION / GROUP BY / subquery) 4.7% — the 10% cap barely binds.
- Schema (joined DDLs) median 6,330 chars (≈ 1.6K tokens), max 16K chars; some dbs have an empty schema → drop.
- Cap 5/db → ≤ 83K ≥ 55K quota. No shortfall.

### Lean Workbook (`InternLM/Lean-Workbook` @ 2e066e31)
- `lean_workbook.json`: **140,214 rows** = `lean_workbook` 57,321 + `lean_workbook_plus` 82,893 (card says 57,231 for
  the first split; file has 57,321). Fields: `natural_language_statement`, `answer`, `tags`, `formal_statement`
  (ends with `:= by sorry`), `split`, `proof` (mostly empty).
- `wkbk_1009.parquet` (25,214 rows) is tactic-state data (`state_before`, `tactic`, images) — not used.
- Some `natural_language_statement` values are proof sketches rather than statements; formal statement is primary.
- Goedel-Pset not needed (quota 55K ≪ 140K).

### DaTikZ-v3 (`nllg/datikz-v3` @ ebc46732) — inspected, replaced by DaTikZ-V4 (D5)
- 145,366 train rows (+542 test). Fields: `caption`, `code`, `image`, `pdf`, `uri`, `origin`, `date`.
- Captions are present but **mostly empty/short**: median 3 words; 81,329 rows < 8 words. arXiv 96,748 rows but only
  20,723 with ≥ 8-word captions; tex.stackexchange 42,654 rows all with text (it is the **question text**, not a
  figure caption).
- Caption ≥ 8 words ∧ code ≥ 500 chars (~150 tokens): **54,108** (SE 33.5K, arXiv 20.0K, other 0.6K) → just under the
  55K quota before dedup. → open question Q4.
- Candidates found: `nllg/DaTikZ-V4` (ungated, 427,753 rows; `caption`, **`vlm_description`** (Qwen2.5-VL-generated
  figure description), `tikz_code`, `source`) and `nllg/DaEdiTikZ` (106,358 pairs / 212,716 directional edit
  instances; edit instructions generated by Qwen3.6-27B).

## Within-source diversity levers (user request 2026-11-18: cheap, effective, per source)

Applied before sampling to quota, all in `config.yaml`:
- Magpie: drop `repeat_count > 0`; prefer high `min_neighbor_distance` (drop the most-similar tail); 35% category cap.
- NuminaMath: source cap 25%, `problem_type` stratify; drop hidden-MCQ letter answers; near-dup MinHash.
- KodCode: **one style per seed question** (instruct/complete/online_judge are rewrites of the same seed; keep one,
  rotating style by hash); stratify subset × difficulty. Magicoder: cap python share (≈ 50%) so other 8 languages stay
  visible. Coding cross-source near-dup.
- TextbookReasoning: subject cap; near-dup on question.
- OpenCharacter: per-character cap and per-question cap (one question → few characters), question group kept in one split.
- SynSQL: ≤ 5 rows/db, stratify complexity × style, trivial ≤ 10%.
- Lean: exact/near-dup on normalized formal statement; mix both splits; tag stratify where tags exist.
- TikZ: origin stratify (arXiv vs SE vs other), near-dup on caption.
- Templates: 3 variants per formal sub-domain.

### DaTikZ-V4 (`nllg/DaTikZ-V4` @ 33734c83) — used (D5)
- 427,753 rows; `file_id`, `caption` (median 0 words), `vlm_description` (median 104 words, Qwen2.5-VL-7B),
  `tikz_code`, `source` (arxiv 290,174 / tex 81,749 / github 42,800 / synthetic 13,030), `png_image` (not loaded).
- Only 127 code files exactly shared with v3. Funnel: drop synthetic → 414,723; description ≥ 25 words → 414,602;
  exact dedup code → 410,807; exact dedup description → 403,992; code ≥ 150 Qwen3 tokens → 369,720.

### tulu-3-sft-personas-instruction-following (@ fe0c7d35) — used in general_chat (D2)
- 29,980 rows; `id`, `prompt`, `messages`, `constraints`. No system/persona message (persona only seeded generation).
- Some rows carry a translated copy ("Instruction en français: …") or ask for output in another language → dropped by
  `build.tulu_personas_if.drop_multilingual_regex` (1,338 rows).

## Implementation decisions and deviations (all in config.yaml)

1. **Language (user decision):** sources treated as English; language-ID **not used**. fastText lid.176 was tested and
   scored plainly English technical prompts 0.6–0.89 (would drop 35–85% of code/math/science rows at 0.9). Replaced by
   a **script filter**: drop rows containing CJK/kana, Hangul, Arabic/Persian/Urdu, Hebrew, Indic or Thai/Lao
   characters, and rows whose letters are > 50% Greek/Cyrillic. Latin diacritics, Greek, Cyrillic, symbols allowed.
   Lean informal text and TikZ original captions with such scripts are removed from the prompt (row kept).
   Magpie's own `language == EN` field is still applied (−11,196 rows). Full-pool scan: `logs/script_scan.md`.
   (Hebrew, Thai, Korean were grouped with the removed scripts; user named Indian/Arabic/Chinese.)
2. **Row id:** `{domain}-{sub_domain}-{source_key}-{source_row_index}` (source key added: Magpie 300K/500K row
   indices collide). `source_row_id` = row index in the raw file.
3. **Safety:** Magpie `llama_guard_2` unsafe rows dropped (7,250). Cheap harmful-intent regex (`clean.safety_regex`)
   on chat/code units (audits `audit/dropped_safety_*`). OpenCharacter contained e.g. "When is the best time to rob a
   convenience store".
4. **Magpie diversity:** `repeat_count > 0` dropped; `min_neighbor_distance < 0.10` → low-priority tier.
5. **KodCode:** `instruct` / `complete` / `online_judge` are rewrites of one seed (`question_id` suffix `_I/_C/_OJ`);
   one style per seed kept, rotated by hash → 172,837 of 351,543.
6. **NuminaMath:** letter answers (A–E) inside "math-word-problem" treated as hidden MCQ (−1,131); missing-figure regex
   (−10,430); one-step arithmetic regex; problems < 40 chars dropped.
7. **E2 multiple choice:** the guide's "A)" / "(B)" pattern would also hit multi-part questions ("(a) explain … (b)
   derive …"). MCQ = ≥ 3 short option lines, or inline "(A) … (B) … (C)", or "A) / B) / C)" line sequence.
8. **TextbookReasoning (D4):** E1/E2 drop; E3-only rows kept as reserve: tier 1 if the question starts with
   "What is/are/does/happens/causes/role…" (`clean.science_reserve_open`), else tier 2. Reserve rows are sampled only
   after tier-0 rows of the same caps are exhausted. Math subject: random 60K pool (≤ 5–10% used).
9. **OpenCharacter:** system message = one-line role-play instruction (`build.opencharacter.system_prefix`) + verbatim
   profile; user = question. Profile and question also in `persona_profile` / `user_turn`. The prefix is an addition
   to the source profile (guide §6 says add a system message only when the source supplies one) — flagged; set
   `system_prefix: ""` to remove. Code questions dropped by a tightened regex (5,382 rows, 1.8%).
10. **SynSQL:** ≤ 5 rows per db chosen round-robin over `question_style`; schema = joined DDLs from `tables.json`
    (median 6.3K chars ≈ 1.6K tokens); knowledge block only when `external_knowledge` is non-empty. Caps inside the
    SQL sub-domain: trivial SQL ≤ 10%, any `sql_complexity` ≤ 45%. Holdout split by **db** (no schema shared between
    train and val/test).
11. **Lean:** exact dedup of formal statements after normalizing the theorem name (140,214 → 105,045). The informal
    text is labelled "Original informal text (for reference)" because some rows hold forum remarks / proof sketches.
12. **TikZ:** source cap 45% within the sub-domain (arxiv would otherwise be 70%).
13. **Dedup:** own vectorized MinHash (128 perms, word 5-grams, xxh32) + LSH banding (b=9, r=13 for 0.8), star edges
    verified by estimated Jaccard. Near-dup text: question for persona/SQL (schema would dominate), description for
    TikZ, name-normalized formal statement for Lean (informal text for cross-domain vs math). Cross-domain keep
    priority: formal > persona > science > coding > general_chat > math (scarcer pools keep the row).
14. **Diversity-first sampling (user request):** loose clusters (Jaccard ≥ 0.5) within sub-domain → `_div_rank`;
    samplers order by (tier, div_rank, seeded random), so one row per near-topic is taken before any second.
15. **Holdout is fixed across mixes/scales:** val/test (2K + 2K per domain; per sub-domain for formal) are carved once
    from the full pool with the default domain rules; every mix samples train from the rest. Group splits: persona by
    question cluster, SQL by db. 500K and 1M variants share the same val/test.
16. **Custom mixes:** `config.yaml: mixes` (`total_rows` or `train_rows`, optional `sub_domain_rows`) or CLI
    `--rows/--sub`. Unreachable fixed sub-domain targets flow to the free sub-domains.
17. **Coding quotas:** Magicoder target 70K and tulu-code 22K fixed; KodCode takes the remainder; domain caps:
    any sub-domain ≤ 50% (relax pass 65%), python ≤ 85%.

## Late changes (after the full clean, 2026-11-18)

18. **Audit-driven rule fixes (guide §7 "tighten and rerun"):**
    - Coding units (Magicoder, KodCode, tulu-code): **E3 only**. E1/E2 matched program I/O specifications ("print
      YES/NO", "output in a single line", "NO\n\nExplanation", "classify the …" inside ML tasks): KodCode lost
      1,221 rows before, 36 after.
    - E1 "no explanation" no longer spans line breaks; E1 "(select|pick) one of" → "(select|pick|choose) the
      correct/right/best answer/option" ("Pick one of the following and explain why" was dropped before).
    - E1 "≤ N words" excludes limits on something other than the answer ("no more than 5 words in all capital
      letters" in tulu-IF).
    - `rule_skip`: NuminaMath skips E2 "How many …?" (counting problems need reasoning; 2,112 rows recovered);
      tulu-IF skips E2 "options:" (format constraint in long writing tasks).
    - Final rule removals: Magpie E1 910 / E2 6,530 / E3 1,099; Numina E1 303 / E2 1,468; OpenCharacter 717 / 4,066 /
      2,296; TextbookReasoning 637 / 15,643 / E3→reserve 132,322; tulu-IF 275 / 19 / 1,359; coding E3 43 total.
19. **Role-play cap 9 → 12 pairs per character** (≤ 2 characters per question unchanged): deduped pool was 158,867
    < 166,666 quota; after the change 183,171. (Announced to the user before it was needed.)
20. **Science reserve in use:** 1M train science = 110,825 strict + 25,787 tier 1 + 26,055 tier 2.
21. **SQL group holdout:** whole databases go to val/test; their ~16K sibling rows are excluded from train
    (SQL train-eligible 62,795).
22. **500K variant:** 500,001 rows (formal 71,332 train vs 71,333 target: rounding).
23. Performance notes: tokenizer preloaded in the parent before forking (`textutils._par`), `TOKENIZERS_PARALLELISM=false`.

## Limitations (to keep in the report)

- No generation: response length cannot be measured; it is enforced by evidence-based elimination (§7) and templates (§6).

## User decisions (2026-11-18)

- **D1 general_chat:** Magpie 300K + 500K-Filtered (500K rows deduped against 300K by prompt text); category cap
  relaxed from 35% to **~50%** (Information seeking). Fallback trigger (a) fired.
- **D2 general_chat:** add `allenai/tulu-3-sft-personas-instruction-following` (29,980 rows) as sub_domain
  `tulu_persona_if` (English-only; drop rows carrying a non-English copy of the instruction; short-answer check).
  Inspection: it is constraint-following with no persona/system message, so it does **not** fit persona_roleplay.
- **D3 persona_roleplay:** OpenCharacter only; caps relaxed to **≤ 9 pairs per character** and **≤ 2 characters per
  question**; splits are made **by question group** (all rows sharing a question stay in one split).
- **D4 science:** strict §7 rules first. Rows dropped **only by E3** form a reserve pool; reserve rows fill only the
  gap between the strict pool (after caps) and the quota. E1/E2 stay hard.
- **D5 TikZ:** **DaTikZ-V4 only** (replaces DaTikZ-v3). Prompt content = `vlm_description` (+ original caption when
  present). `synthetic` source (13,030 rows, generator unstated) **dropped**. Code ≥ ~150 tokens. Stratify by
  arxiv / tex / github. Prompts must be explicit instructions (user: "formulated as questions or instructions so the
  target model generates what we need").
- **D6 diversity:** cheap per-source diversity levers (section above), user request.
- **D7 custom mixes:** final pipeline must allow other distributions ("more math, less X") by specifying rows.

## Open questions

(none pending)

## Previously open (resolved above)


- Q1 general_chat shortfall under the 35% cap (see Magpie above).
- Q2 persona_roleplay cannot reach 167K from OpenCharacter.
- Q3 science likely below 167K after short-answer rules.
- Q4 TikZ at ~54K before dedup; DaTikZ-V4 as replacement/extension?
- Q5 modular "custom mix" design (user request): agree on the interface.
