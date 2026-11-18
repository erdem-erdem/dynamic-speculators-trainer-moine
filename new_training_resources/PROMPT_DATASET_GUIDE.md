# Dataset Assembly Guide: Multi-Domain Prompt Benchmark (Qwen3-8B)

This document is a complete brief for an AI agent. Follow it to download, process, filter, assemble and export the final prompt dataset. Read the whole document before starting, and read `README.md` in this directory first (paths, environment, git rules). Where it says VERIFY, a fact was not confirmed during research: check it yourself and record what you find in `DECISIONS.md`.

**Important: there is no generation step in this task, but there is plenty of filtering.** You produce the *final prompt dataset* directly, and you are expected to filter heavily and in as many stages as needed: language, quality, source-specific rules, short-answer elimination, deduplication, safety, stratified sampling. The only thing that is not available is filtering *based on generated responses*, because nothing is generated in this task (responses will be generated later by the user, outside this task). All length-related decisions must therefore be made from evidence available in the data itself: the prompt wording, the source's metadata, and stored responses where they exist (section 7). Add more filtering stages whenever the data shows a need; just log them in `DECISIONS.md`.

---

## 1. Goal and context

We are building a **multi-domain English prompt benchmark** for domain-adaptation experiments on an LLM. **The target model is can change**, one example is **Qwen3-8B**. It may be referred to as target model in the document.

- We need **prompts**. Responses will be generated later with Qwen3-8B. Stored responses from source datasets are optional and are used only as *evidence* about expected answer length (section 7).
- Domains must be **evaluable separately** and compared with each other. For the "formal and structured languages" domain we report results as a **mean over the domain** and also **independently per sub-domain** (SQL, Lean, TikZ).
- Target size is **about 1,000,000 rows**. A **500K variant** (half of everything) must be producible by changing one config value.
- Domains are weighted **roughly equally**.
- This is a **research-only** project. Dataset licenses are not a concern (section 14).
- **Downstream use (context only, not part of this task):** later, outside this task, training subsets of about 10K, 24K, ... rows are drawn from `train`, and smaller subsets from `validation` for in-distribution evaluation. Responses and hidden-state stores are made per subset, later. To make those subsets reproducible and balanced, every row carries a `sample_order` (section 8, section 9 step 12).

## 2. Hard requirements (rules)

Treat these as non-negotiable. If a source violates one, drop the source or the offending rows and log it.

1. **English only.** Use the dataset's language field if present, otherwise a language-ID model (e.g. `fasttext` lid.176 or `langdetect`). Keep prompts with English confidence >= 0.9.
2. **Exclude NVIDIA Nemotron post-training datasets and anything derived from them.** This includes Llama-Nemotron-Post-Training-Dataset, Nemotron-Science, Nemotron-RL-* sets, and any mixture that bundles them (SmolTalk2, the full MegaScience mixture).
3. **Exclude CodeAlpaca and anything derived from it.** This includes Code Alpaca 20K, **Evol-CodeAlpaca**, Magicoder-Evol-Instruct-110K, Tulu-3-SFT-mixture (contains Evol-CodeAlpaca) and Infinity-Instruct (contains Code Alpaca rows).
4. **Long outputs.** Every prompt must be one that naturally leads to a response of about 300+ tokens when Qwen3-8B answers it. No classification, multiple-choice or short-answer tasks. Since we cannot measure this by generating, we enforce it through (a) evidence-based elimination of short-answer prompts (section 7) and (b) prompt formulation that asks for long, structured answers (section 6).
5. **Scale.** At least ~5,000 usable prompts per domain are needed for separate validation and test sets. In practice we target ~167K per domain.
6. **Per-prompt content preferred.** Prompts that carry their own specifics (a schema, a persona, a seed snippet, a formal statement, a caption) are more valuable than context-free prompts.
7. **Clean domain labels.** Every row carries `domain` and `sub_domain` labels (section 8), taken from each dataset's own structure.
8. **Downloadable** from Hugging Face (or another public source). If a source is gated or needs login, stop and tell the user (section 12).
9. **No test leakage.** Validation and test sets are deduplicated against the train set and against each other (section 9).
10. **Do not invent data.** If a column or subset named in this guide does not exist, do not guess. Inspect the dataset, adapt, and document the change in `DECISIONS.md`.

## 3. Final mix (default: ~1M rows)

Six domains, about 166.7K rows each. Numbers are **final row counts** (train + validation + test).

| # | Domain (`domain`) | Sub-domains (`sub_domain`) | Quota |
|---|---|---|---|
| 1 | `general_chat` | Magpie task categories (section 5.1) | ~167K |
| 2 | `math` | NuminaMath problem types (section 5.2) | ~167K |
| 3 | `coding` | `magicoder`, `kodcode`, `tulu_personas_code` | ~167K |
| 4 | `science` | TextbookReasoning subjects (section 5.4) | ~167K |
| 5 | `persona_roleplay` | `opencharacter` | ~167K |
| 6 | `formal_structured` | `sql`, `lean`, `tikz` (equal thirds, ~55K each) | ~167K |

**500K variant:** multiply every quota by 0.5 (formal sub-domains ~27.5K each).

**No oversampling.** There is no later generation-based filtering stage that would shrink the data after assembly, so there is no need for a larger candidate pool. All filtering (language, quality, source-specific, short-answer, dedup, and so on) happens before assembly; then each domain is sampled down to its quota from what survives. If a domain's surviving pool is smaller than its quota, use the fallbacks in section 11 and report the actual counts. Never exceed a domain's quota by more than 5%.

## 4. Decisions already made (do not revisit without asking the user)

- The "formal and structured languages" domain **combines SQL, Lean 4 and TikZ in equal parts**. The `sub_domain` label must be preserved on every row, so speedups can be reported both as a domain mean and per sub-domain.
- Magpie is used **without Math, Coding and Role-playing rows**, so general chat is a clean chat/writing domain.
- Magpie source: `Magpie-Llama-3.1-Pro-300K-Filtered` exists and is the primary source. Its category distribution is unknown, so the first action is to compute it (section 5.1). The 500K-Filtered version is the fallback if problems appear.
- NuminaMath is used as a **verifiable-answer subset** (word problems with concrete final answers); proof and multiple-choice problems are dropped.
- TextbookReasoning is used **alone**, never as part of the full MegaScience mixture.
- Coding pools Magicoder-OSS-Instruct, KodCode and Tulu personas-code.
- SmolTalk2, Tulu-3-SFT-mixture, Infinity-Instruct, Magicoder-Evol-Instruct, full MegaScience and all NVIDIA Nemotron sets are **excluded**.
- **No generation in this task, and therefore no filtering that depends on generated responses.** Every other kind of filtering is allowed and expected, in as many stages as needed. Short-answer prompts are removed only on *clear evidence* from the data itself (section 7); when in doubt, keep.
- Prompts for SQL, Lean and TikZ need explicit formulation (section 6). Chat-style sources can use their prompts directly.
- Licenses are not a constraint (section 14).
- Tulu personas-instruction-following (~30K) is **optional** and not part of the default mix.

## 5. Sources and per-source recipes

For every source: download, inspect the schema (print columns, 3 sample rows, row count), then apply the recipe. Column and subset names below come from research notes and may differ in the actual dataset. VERIFY each before relying on it. Apply the short-answer policy (section 7) wherever a recipe says "short-answer check".

### 5.1 General chat and writing: Magpie

- Primary: `Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered` (exists; category distribution unknown).
- Fallback / extension: `Magpie-Align/Magpie-Llama-3.1-Pro-500K-Filtered`.
- Known fields (from the 500K card; confirm on the 300K set): `task_category` (about 11 classes: e.g. Math, Coding & Debugging, Information seeking, Creative writing, Advice seeking, Role playing, Editing, Brainstorming, Planning, Reasoning, Data analysis), `difficulty`, `input_quality`, `response_length`.
- **Step 0 (mandatory): compute and save the `task_category` distribution** of the full 300K set, before and after dropping rows. Save it to `REPORT.md` and `audit/magpie_category_distribution.csv`.
- Recipe:
  1. **Drop** `task_category` in {Math, Coding & Debugging, Role playing}. Print the actual category values first and match case-insensitively; names can vary.
  2. Drop rows with the lowest `input_quality` classes (keep "good"/"excellent" if that scheme exists).
  3. Short-answer check (section 7). Magpie prompts are free-form chat, so use the prompt wording first and `response_length` only as supporting evidence.
  4. Stratify by `task_category` so no single category exceeds ~35% of the domain.
  5. `sub_domain = task_category` (lowercase, snake_case).
- **Problem triggers for the fallback:** (a) fewer than ~185K rows survive the filters (the quota plus a ~10% margin for dedup and splits), or (b) the distribution is so skewed that the 35% cap cannot be met (for example, Information seeking is > 60% of what remains). In either case, add rows from the 500K-Filtered set (dedup against the 300K rows by prompt text) and rebalance. Log which trigger fired and how many rows were added.

### 5.2 Math: NuminaMath-1.5

- Source: `AI-MO/NuminaMath-1.5` (also `project-numina/NuminaMath-1.5`), ~896K rows.
- Fields (VERIFY): `problem`, `solution`, `answer`, `problem_type`, `question_type`, `source`, and possibly validity flags such as `problem_is_valid` / `solution_is_valid`.
- No official filtered release is known. Filter it ourselves:
  1. Keep `question_type` = word problem; drop multiple-choice and proof. Print distinct values first and map accordingly.
  2. Keep rows with a non-empty, concrete `answer` (not "proof", not "notfound", not empty). This is the verifiable-answer requirement.
  3. If validity flags exist, keep only rows where both are valid.
  4. Do **not** drop math problems because the stored answer or solution is short. Qwen3-8B will reason step by step, so a short final answer says nothing about response length. (Math is exempt from the stored-response part of section 7.)
  5. Drop problems that depend on a missing figure or image, and problems that are clearly one-step arithmetic ("What is 12 + 7?").
  6. Stratify by `source` so no single competition source exceeds ~25%.
  7. `sub_domain = problem_type` (snake_case).
- Optional alternative: OpenR1-Math-220k (a verified subset built on NuminaMath-1.5). It is smaller; use it only if the filtered Numina pool is too thin. VERIFY details first.
- **Overlap note:** Goedel-Pset (Lean) is built from Numina problems. If Goedel is used, dedup it against this domain (section 9).

### 5.3 Coding: Magicoder + KodCode + Tulu personas-code

Pool all three into one domain with `sub_domain` = source name. Stratify so no source exceeds ~50% of the domain, unless another one is exhausted.

**a) Magicoder-OSS-Instruct-75K** (`ise-uiuc/Magicoder-OSS-Instruct-75K`)
- 75,197 rows. Each prompt is grounded in a real open-source seed snippet (per-prompt content).
- Use the `problem` column as the prompt. **Do not** use Magicoder-Evol-Instruct-110K (derived from Evol-CodeAlpaca).
- Quota ~70K after dedup and filtering; use all that survive.

**b) KodCode-V1** (`KodCode/KodCode-V1`)
- ~487K rows with ~12 subsets by source (e.g. LeetCode, Codeforces, APPS, Taco, package-specific sets) and difficulty labels. VERIFY subset and field names.
- **Drop any subset derived from Magpie** (it would overlap the general-chat domain) and any Evol-derived subset (possible CodeAlpaca lineage). If unsure about a subset's lineage, read its description and log your choice.
- Prefer subsets whose prompts carry per-prompt content (package/library docs, function signatures).
- Quota ~70K. Stratify by subset and difficulty.

**c) tulu-3-sft-personas-code** (`allenai/tulu-3-sft-personas-code`)
- ~35K rows of persona-conditioned Python problems. This is a standalone dataset and is clean; the Tulu-3-SFT-mixture is not.
- Quota ~22K (more if the others fall short).

Coding checks: English only; the prompt must ask for code or a code explanation, not a one-line snippet or a yes/no; short-answer check (section 7); dedup across the three sources.

### 5.4 Science: TextbookReasoning

- Source: `MegaScience/TextbookReasoning` (651,840 rows). **Use this dataset only**, never `MegaScience/MegaScience` (it contains Nemotron-Science).
- Fields (VERIFY): question, reference answer, `subject` (7 subjects: medicine, math, biology, computer science, physics, chemistry, economics).
- Recipe:
  1. Short-answer check (section 7). This dataset has many closed-form questions with one-word or numeric reference answers, so the check matters here. Apply rules E1 and E2 to the question wording and E3 to the reference answer.
  2. Drop multiple-choice-style questions (detect "A)", "(A)", "Options:", "Which of the following", etc.).
  3. The `math` subject overlaps the math domain: drop it or cap it at <= 5%.
  4. Stratify by `subject` so no subject exceeds ~25%.
  5. `sub_domain = subject`.
- Note: a question with a short reference answer is **not** automatically removed. A question like "Explain why the sky is blue" with a one-line reference answer stays; "What is the SI unit of force?" goes (section 7).

### 5.5 Persona role-play: OpenCharacter

- Source: `xywang1/OpenCharacter`, **Synthetic-Dialogue subset**. ~20K characters, ~306K dialogue pairs overall. VERIFY the subset/config name and its row count.
- Each row carries a detailed character profile (per-prompt content). Build the model input as: **system message = character profile**, **user message = the user turn**. Keep profile and question in separate columns too.
- Recipe:
  1. Keep one to three dialogue pairs per character so that a handful of characters do not dominate.
  2. Short-answer check (section 7); drop questions that are closed-form (yes/no, single fact) when they carry no request to explain, describe or discuss.
  3. Questions come from Alpaca/LIMA/PersonaHub-Instruct-style sources, not CodeAlpaca. Still drop clearly code-related questions (they overlap the coding domain).
  4. `sub_domain = opencharacter`.

### 5.6 Formal and structured languages: SQL + Lean + TikZ (equal thirds)

All three go into `domain = formal_structured` with `sub_domain` in {`sql`, `lean`, `tikz`}. Each gets the same quota (~55K at 1M; ~27.5K at 500K) and its own held-out val/test sets (section 9). These sources are **not chat-style**; each needs a prompt template (section 6).

**a) SQL: SynSQL-2.5M** (`seeklhy/SynSQL-2.5M`)
- 2,544,390 samples; each is a quadruple of database, question, SQL query and chain-of-thought solution, over 16,583 synthetic databases. VERIFY the exact column names.
- Per-prompt content: the database schema (plus external knowledge if the row has it).
- Recipe:
  1. **Cap rows per database** (`db_id`) at 5 to 10, so the sub-domain has real schema diversity instead of templated repetition.
  2. Stratify by complexity label and question style (the dataset has several linguistic styles). Keep this metadata in `meta`.
  3. Cap trivial queries (single-table SELECT, no joins) at ~10% of the sub-domain. This is a diversity rule, not a length rule.
  4. Sample after the per-database cap; the dataset is huge.
  5. The stored CoT solutions are long, which is supporting evidence that a "reason, then write SQL" prompt elicits long answers (section 6).

**b) Lean 4: Lean Workbook** (`InternLM/Lean-Workbook`, 57,231 problems + 82,893 in the "Plus" split)
- Per-prompt content: a formal theorem statement in Lean 4. Keep it verbatim. Also keep the informal statement if present.
- Use rows from both splits as needed to reach the quota (~140K available).
- Optional extension: `Goedel-LM/Goedel-Pset-v1` (1.64M per the paper, 1.73M per the card). Use it only if Lean Workbook cannot fill the quota, and dedup it against the math domain.
- Dedup identical or near-identical theorem statements.
- Do **not** drop Lean rows because a stored proof is short; the template (section 6) asks for explanation as well as the proof.

**c) TikZ: DaTikZ-v3** (`nllg/datikz-v3`, ~145,908 rows)
- Per-prompt content: the figure caption/description. Stored TikZ code is long.
- Drop rows with empty or trivially short captions (< ~8 words) and rows whose stored code is trivially short (< ~150 tokens) when present. Here a short stored artifact *is* clear evidence, because the template asks the model to produce that artifact.
- Optional: `nllg/DaEdiTikZ` (TikZ editing: source program + edit instruction). Use only if DaTikZ-v3 cannot fill the quota. VERIFY size and fields.

### 5.7 Optional extra (not in the default mix)

`allenai/tulu-3-sft-personas-instruction-following` (~30K). Persona-conditioned instruction following with constraints. Too small for an equal domain; add only on request, for example as a ~25K slice inside `general_chat`.

## 6. Prompt formulation (making sure prompts lead to long answers)

The final dataset must contain prompts that naturally lead to long generations. Two groups of sources:

**Group A: use the source prompt directly (chat-style).** Magpie, NuminaMath (`problem`), TextbookReasoning (question), KodCode, Magicoder-OSS (`problem`), Tulu personas-code, OpenCharacter (system = character profile, user = question). Do not rewrite the text. At most add a system message when the source provides one. For these, length is controlled by the short-answer elimination policy (section 7).

**Group B: examine and template (not chat-style).** SQL, Lean and TikZ rows are raw data (schema + question, formal statement, caption). A bare statement could produce a one-line answer, so you must wrap each in an instruction template that asks for a structured, long response.

Rules for every template:

1. Ask for **reasoning or a plan, then the artifact, then an explanation**. Never use "output only the code/query/proof" or "no explanation" wording.
2. Keep the per-prompt content verbatim inside the template (schema, statement, caption).
3. The template must work for every row of the sub-domain without edits.
4. Prepare **three phrasing variants** per sub-domain and assign them deterministically (hash of the row id modulo 3). Store the choice in a `template_id` column. All variants must ask for the same structure.
5. Do not mention the target model, evaluation or lengths ("write at least 300 tokens" is not allowed).

Starting drafts (adapt after inspecting the data; keep the structure):

*SQL*
```
You are given the following SQLite database schema:

{schema}

{external_knowledge_block_if_any}

Question: {question}

Write the SQL query that answers the question. First explain your reasoning step by step: which tables and columns are needed, how they are joined, and what filtering, grouping or ordering is required. Then give the final query in a ```sql block, and finish by explaining briefly how the query works.
```

*Lean 4*
```
Here is a theorem statement in Lean 4 (with Mathlib):

```lean4
{formal_statement}
```

Write a complete Lean 4 proof. First explain the mathematical idea and the proof strategy, then give the full proof in a ```lean4 block, and finish by walking through the key steps and tactics you used.
```

*TikZ*
```
Write a complete, compilable LaTeX document that uses TikZ to draw the following figure.

Caption: {caption}

First describe your plan for the figure (the shapes, coordinates, colors, labels and layout). Then give the full code in a ```latex block, and finish by explaining the main parts of the code.
```

**Evidence available instead of generation:** (a) the stored long CoT/code/proofs in the source (SynSQL CoT, TikZ code length) shows the artifact itself is long, and (b) the template explicitly asks for plan + artifact + explanation. Since the agent does not generate, it cannot measure actual lengths. State this limitation in `DECISIONS.md` and write `prompt_templates.md` containing the final templates and **five fully rendered example prompts per sub-domain**, so the user can review them.

(Do not run Qwen3-8B or any GPU job: the GPUs are used by other processes. The Qwen3 tokenizer on CPU is fine for `prompt_tokens`.)

## 7. Short-answer elimination policy (evidence-based only)

We remove prompts that will clearly lead to short answers. But Qwen3-8B often answers at greater length than the source's stored response, so **a short stored response alone is not enough to eliminate a row**. When in doubt, keep the row.

**Eliminate a row if at least one of these holds (clear evidence):**

- **E1: the prompt constrains the output to be short.** Examples: "answer with a single word", "yes or no", "true or false", "give only the final answer", "in one sentence", "just the number", "name the ...", "list the name of ...", "choose the correct option".
- **E2: the task is inherently closed.** Multiple choice (options pattern such as "A)", "(B)", "Options:"), classification or labeling, single-entity extraction, true/false, fill-in-the-blank, a single numeric or factoid lookup ("What is the capital of ...", "What is the unit of ...", "How many ...").
- **E3: both of the following hold.** (i) The source's own metadata or stored response is clearly short or single-sentence: for example the stored response is one sentence or at most ~25 Qwen3 tokens, or `question_type`/`response_length` marks it as short; **and** (ii) the prompt contains no open-ended request (explain, describe, discuss, why, how, step by step, write, compare, outline, analyze, justify, summarize, give examples, tell me about, ...).

**Do not eliminate (not clear evidence):**
- A short stored response with an open-ended prompt (condition E3(ii) fails).
- A stored response of two or more sentences, unless E1 or E2 applies.
- Anything in the math domain on the basis of a short stored answer or solution (section 5.2).
- Lean and SQL rows on the basis of short stored targets (section 5.6; the template creates the length).
- A row where the prompt wording is ambiguous.

**Implementation requirements:**
- Put every pattern list (E1/E2 regexes, open-ended keywords) and every threshold (the ~25-token and TikZ limits) in `config.yaml`.
- Log the number of rows removed by each rule (E1, E2, E3) per source.
- Save an audit sample for review: `audit/dropped_{rule}_{source}.jsonl` with 50 random dropped rows per rule per source (prompt, stored response if any, which pattern matched), and `audit/kept_borderline_{source}.jsonl` with 50 random kept rows that have a short stored response but an open-ended prompt.
- If an audit sample shows a rule is removing rows that are plainly long-answer prompts, tighten that rule and rerun. Record the change in `DECISIONS.md`.

## 8. Output schema

Write each split as Parquet (preferred) and JSONL. One row per prompt:

| Column | Description |
|---|---|
| `id` | Stable unique id: `{domain}-{sub_domain}-{source_row_index}` |
| `domain` | One of the six domain names (section 3) |
| `sub_domain` | Label inside the domain (sections 3 and 5) |
| `source_dataset` | HF dataset id |
| `source_subset` | Subset/config name or empty |
| `source_row_id` | Original row index or id |
| `messages` | Chat-format list, e.g. `[{"role":"system","content":...},{"role":"user","content":...}]`. A system message only when the source supplies one (persona profile) |
| `prompt_text` | Flattened prompt (system + user) used for dedup |
| `template_id` | 0-2 for templated sub-domains (SQL/Lean/TikZ), otherwise null |
| `per_prompt_content_type` | `schema`, `persona`, `seed_snippet`, `formal_statement`, `caption`, `none`, ... |
| `prompt_tokens` | Prompt length with the Qwen3 tokenizer (`Qwen/Qwen3-8B`) |
| `source_response_tokens` | Length of the source's stored response if any, else null (informational) |
| `meta` | JSON string with source-specific extras (difficulty, complexity, subject, db_id, ...) |
| `license` | License of the source dataset (informational) |
| `split` | `train`, `validation` or `test` |
| `sample_order` | Integer rank for drawing nested subsets: within each (`split`, `domain`), a seeded random order stratified by `sub_domain`, so the first N rows of a domain form a balanced subset for any N (section 9 step 12) |

Do not include generated responses; there are none in this task. A separate `source_response` column is optional.

## 9. Cleaning, deduplication and splits

Apply in this order:

1. **Schema normalization and prompt building:** build `messages` and `prompt_text` (section 6 for templated sub-domains). Strip whitespace, normalize unicode (NFC), remove null bytes.
2. **Language filter:** English only.
3. **Basic quality filters:** drop empty prompts, prompts shorter than 5 tokens (templated prompts excepted), prompts longer than 6,000 tokens, and prompts that are mostly non-text.
4. **Source-specific filters:** section 5.
5. **Short-answer elimination:** section 7.
6. **Exact dedup:** hash of normalized `prompt_text`, within and across sources.
7. **Near-dup dedup:** MinHash LSH (e.g. `datasketch`) on word 5-grams, Jaccard threshold ~0.8. Run it within each domain **and across domains** (Magpie vs coding, Numina vs the science `math` subject vs Lean/Goedel, etc.). When a duplicate crosses domains, keep it in the better-fitting domain.
8. **Contamination check against excluded data** (section 13): if the user supplies local copies of Nemotron prompt sets or CodeAlpaca, drop n-gram matches. If not available, skip it and note that in the report. Do not download Nemotron data just to check.
9. **Sample to quota:** from the surviving pool of each domain, draw a stratified sample down to the quota (stratify by `sub_domain`; use the caps in section 5), with seed `1234`. For `formal_structured`, draw equal thirds.
10. **Carve out splits:** for every domain, and **for each formal sub-domain separately**, hold out **2,000 validation + 2,000 test** prompts (stratified by `sub_domain`, seed `1234`). Everything else is `train`. For the formal domain this means 3 x 2K validation + 3 x 2K test held out. 
11. **Final leak check:** run the near-dup check (step 7) between train and validation/test and between validation and test. Remove a train row if it is a near-duplicate of a held-out row.
12. **Subset order:** assign `sample_order` within each (`split`, `domain`) with seed `1234`, interleaving `sub_domain`s in proportion to their share (for `formal_structured`: equal thirds), so any prefix is stratified. Verify it in `REPORT.md`: for N = 1K, 4K, 10K (train) and 500, 1K (validation), print the `sub_domain` counts of the first N rows per domain.

## 10. Pipeline stages

1. **Download and inspect.** Download each source with the `datasets` library into `data/raw/{source}/`. Print schema, row count, 3 sample rows and the license from the card. Save `inventory.json`. Compute the Magpie category distribution (section 5.1, step 0).
2. **Per-source processing and prompt building.** Apply section 5 and section 6, writing `data/processed/{domain}/{sub_domain}.parquet` in the schema of section 8.
3. **Cleaning.** Apply section 9, steps 1 to 8, including the evidence-based short-answer elimination (section 7) with audit samples.
4. **Assembly.** Sample to quota, carve out splits, run the final leak check (steps 9 to 12), and export `data/final/{train,validation,test}.parquet` and `.jsonl`. Write `REPORT.md`.

## 11. Fallbacks

- **Shortfall in a domain** (surviving pool < quota): top up from the same domain's other sources first. Magpie: add rows from 500K-Filtered (section 5.1). Math: OpenR1-Math or relaxed Numina caps. Coding: relax the per-source 50% cap, use more of Tulu personas-code. Science: relax subject caps (up to 35%), allow the math subject up to 10%. Role-play: allow up to 5 dialogue pairs per character.
- **Shortfall in a formal sub-domain:** Goedel-Pset (Lean) or DaEdiTikZ (TikZ), after dedup. For SQL, relax the per-database cap to 20.
- **Role-play too thin after filtering:** add `tulu-3-sft-personas-instruction-following` as a second persona sub-domain.
- **Short-answer rule too aggressive** (a source loses more than ~50% of its rows to E1-E3): inspect the audit samples, tighten the patterns if they are wrong, and otherwise report the loss and use the fallbacks above.
- **Possible 7th domain (not requested):** SmolTalk v1 `smol-rewrite`, `smol-summarize`, `smol-constraints` (~193K rows; each prompt carries a document plus a style spec). Their responses are short on average (~180 to 230 tokens), so many rows would fail the long-output rule. Use only on request.

## 12. Stop-and-ask conditions

Stop and report to the user instead of improvising when:

- A source requires login, gating or acceptance of terms.
- A column, subset or category named in this guide does not exist and no obvious equivalent is available.
- A domain's surviving pool is below its quota and the fallbacks in section 11 cannot fill it.
- You find evidence that a source contains Nemotron-derived or CodeAlpaca-derived content that this guide does not already list.

## 13. Excluded sources (do not use)

| Source | Reason |
|---|---|
| NVIDIA Nemotron post-training datasets and derivatives (Llama-Nemotron-Post-Training-Dataset, Nemotron-Science, Nemotron-RL-*, incl. structured-output sets) | Explicit exclusion |
| `HuggingFaceTB/smoltalk2` | Contains ~3.64M Llama-Nemotron rows |
| `MegaScience/MegaScience` (full mixture) | Contains Nemotron-Science; use TextbookReasoning alone |
| CodeAlpaca 20K, Evol-CodeAlpaca, `Magicoder-Evol-Instruct-110K` | Explicit exclusion (CodeAlpaca lineage) |
| `allenai/tulu-3-sft-mixture` (whole mix) | Contains Evol-CodeAlpaca (107,276 prompts). Standalone Tulu persona datasets are fine |
| `BAAI/Infinity-Instruct` | Contains Code Alpaca 20K rows |
| `Salesforce/xlam-function-calling-60k`, `Team-ACE/ToolACE` | Short JSON outputs; fail the long-output rule |
| `allenai/WildChat-4.8M` and derivatives | Multilingual, no topic labels; not needed for this mix |

WildChat-derived prompts recur inside other mixes; the near-dup pass (section 9) handles any that arrive through Magpie or Tulu personas.

## 14. Licensing

Licenses are not a constraint: the data is for research only. Record each source's license in `inventory.json` and in the `license` column for information, but do not stop, filter or ask the user because of a license. The only access-related stop condition is gating or login (section 12).

## 15. Deliverables

Leave the following in the working directory:

1. `data/raw/` (or a manifest if the data is too large to keep) and `data/processed/`.
2. `data/final/{train,validation,test}.parquet` and `.jsonl` for the chosen size (1M by default; 500K via config).
3. `inventory.json`: per source, the dataset id, revision/commit hash, license from the card, and row counts at each pipeline stage.
4. `DECISIONS.md`: every deviation from this guide and the result of every VERIFY item (column names, subset names, sizes, gating, Magpie fallback trigger, rule changes after audits).
5. `prompt_templates.md`: the final SQL/Lean/TikZ templates, the three variants for each, and five rendered examples per sub-domain.
6. `audit/`: Magpie category distribution and the short-answer audit samples (section 7).
7. `REPORT.md` containing:
   - a table per (domain, sub_domain) with source rows, rows after each filter, rows removed by E1/E2/E3, dedup removals, final train/validation/test counts, mean and median prompt tokens, mean and median stored-response tokens (where available) and `per_prompt_content_type`;
   - label distributions per domain;
   - the list of unresolved items.
8. `scripts/` with all code, runnable from a single `config.yaml` (quotas, thresholds, regex lists, seeds, the 1M/500K switch).

## 16. Verification checklist (known unknowns)

Record the result of each in `DECISIONS.md`:

- [ ] Magpie 300K-Filtered: row count, full `task_category` distribution, rows after dropping Math, Coding & Debugging and Role playing, and whether a fallback trigger (section 5.1) fired.
- [ ] Exact NuminaMath-1.5 column and value names (`question_type`, `problem_type`, `answer`, validity flags) and how many rows pass the verifiable filter.
- [ ] KodCode subset names, which ones derive from Magpie or Evol sources, and the field holding the prompt.
- [ ] OpenCharacter: name of the Synthetic-Dialogue subset, its row count, and how profile and question are stored.
- [ ] SynSQL-2.5M column names (schema, question, external knowledge, complexity, style).
- [ ] Lean Workbook field names (formal statement, informal statement) and Goedel-Pset size, only if used.
- [ ] DaTikZ-v3 field names (caption, code) and whether captions are present in the public version.
- [ ] TextbookReasoning field names and subject labels.
- [ ] Whether any listed source is gated.
- [ ] How many rows each short-answer rule (E1, E2, E3) removed per source, and the outcome of the audit review.

## 17. Working rules for the agent

- Use seed `1234` everywhere and record it in `config.yaml`.
- Run small tests (e.g. 1,000 rows per source) before full downloads and dedup.
- Log row counts after every filter so the funnel in `REPORT.md` is exact.
- Do not delete raw data; write processed outputs next to it.
- Never silently change quotas, thresholds or source lists. If you must, log it in `DECISIONS.md` and flag it in your final message.
- When a rule is ambiguous for a given row, keep the row.
