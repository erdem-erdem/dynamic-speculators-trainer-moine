# DECISIONS — prompt dataset curation

Living record of VERIFY results (guide §16), deviations, and open questions. Newest status first.

## Status / resume point (2026-11-18)

- **Stage 1 (download + inspect) done** for all 11 sources (+ `nllg/DaTikZ-V4` and `nllg/DaEdiTikZ` cards only).
- **Blocked on user decisions** (guide §12): see "Open questions" below. No filtering/dedup has been run.
- Resume: `./run.sh scripts/s1_download.py` (skips done sources), `./run.sh scripts/s1_inspect.py [key]`,
  `./run.sh scripts/s1_magpie_distribution.py`, `./run.sh scripts/s1_synsql_to_parquet.py`.
  Inspection output: `logs/inspect/{key}.txt` (not committed; regenerable).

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

### DaTikZ-v3 (`nllg/datikz-v3` @ ebc46732)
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
