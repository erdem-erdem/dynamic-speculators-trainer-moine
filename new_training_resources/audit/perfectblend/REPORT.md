# Overlap with mlabonne/open-perfectblend

Our prompt pools compared with [mlabonne/open-perfectblend](https://huggingface.co/datasets/mlabonne/open-perfectblend) @ `af60f3c1` (1,420,909 conversations, 885,978 distinct first prompts). Scripts: `scripts/perfectblend/pb_compare.py`, `pb_report.py`. Measured, not estimated.

## 1. Headline

![By domain](figures/by_domain.png)

Each of our rows gets the strongest category that applies (definitions at the end).

|                              | v1 pool             | v2 refined pool     |
|:-----------------------------|:--------------------|:--------------------|
| exact                        | 145,474 (7.34 %)    | 80,442 (5.77 %)     |
| exact (ignoring punctuation) | 578 (0.03 %)        | 526 (0.04 %)        |
| near-identical               | 3,384 (0.17 %)      | 1,281 (0.09 %)      |
| very similar (cos ≥ 0.90)    | 33,076 (1.67 %)     | 19,277 (1.38 %)     |
| related (0.85–0.90)          | 63,859 (3.22 %)     | 42,616 (3.06 %)     |
| distinct (< 0.85)            | 1,735,147 (87.57 %) | 1,249,986 (89.66 %) |
| **rows**                     | 1,981,518           | 1,394,128           |

- **v1 pool:** 149,436 rows (7.54 %) are exact or near-identical copies of a PerfectBlend prompt; 33,076 more are very similar (same task, other wording).
- **v2 refined pool:** 82,249 rows (5.90 %) are exact or near-identical copies of a PerfectBlend prompt; 19,277 more are very similar (same task, other wording).

## 2. By domain

|                                          |   rows | exact             | exact_loose   | near_identical   | very_similar    |
|:-----------------------------------------|-------:|:------------------|:--------------|:-----------------|:----------------|
| ('v1 pool', 'coding')                    | 282382 | 0 (0.00 %)        | 0 (0.00 %)    | 2 (0.00 %)       | 2,898 (1.03 %)  |
| ('v1 pool', 'formal_structured')         | 544435 | 0 (0.00 %)        | 0 (0.00 %)    | 0 (0.00 %)       | 1 (0.00 %)      |
| ('v1 pool', 'general_chat')              | 204788 | 10 (0.00 %)       | 3 (0.00 %)    | 14 (0.01 %)      | 466 (0.23 %)    |
| ('v1 pool', 'math')                      | 497031 | 142,324 (28.63 %) | 102 (0.02 %)  | 3,238 (0.65 %)   | 25,263 (5.08 %) |
| ('v1 pool', 'persona_roleplay')          | 183171 | 3,135 (1.71 %)    | 469 (0.26 %)  | 119 (0.06 %)     | 3,921 (2.14 %)  |
| ('v1 pool', 'science')                   | 269711 | 5 (0.00 %)        | 4 (0.00 %)    | 11 (0.00 %)      | 527 (0.20 %)    |
| ('v2 refined pool', 'coding')            | 240029 | 0 (0.00 %)        | 0 (0.00 %)    | 2 (0.00 %)       | 1,024 (0.43 %)  |
| ('v2 refined pool', 'formal_structured') | 242690 | 0 (0.00 %)        | 0 (0.00 %)    | 0 (0.00 %)       | 0 (0.00 %)      |
| ('v2 refined pool', 'general_chat')      | 203466 | 9 (0.00 %)        | 3 (0.00 %)    | 12 (0.01 %)      | 456 (0.22 %)    |
| ('v2 refined pool', 'math')              | 361942 | 77,520 (21.42 %)  | 71 (0.02 %)   | 1,151 (0.32 %)   | 13,987 (3.86 %) |
| ('v2 refined pool', 'persona_roleplay')  | 166000 | 2,909 (1.75 %)    | 450 (0.27 %)  | 108 (0.07 %)     | 3,591 (2.16 %)  |
| ('v2 refined pool', 'science')           | 180001 | 4 (0.00 %)        | 2 (0.00 %)    | 8 (0.00 %)       | 219 (0.12 %)    |

### 2b. Math, by NuminaMath source

NuminaMath-1.5 itself contains `orca_math` (built from microsoft/orca-math-word-problems-200k) and `metamath` (from MetaMathQA); PerfectBlend includes both originals.

| NuminaMath source   |   v1 rows | v1 copies         |   v2 rows | v2 copies        | matched PerfectBlend source              |
|:--------------------|----------:|:------------------|----------:|:-----------------|:-----------------------------------------|
| cn_k12              |    136514 | 9 (0.01 %)        |    108591 | 6 (0.01 %)       | MetaMathQA 9                             |
| orca_math           |    133898 | 133,888 (99.99 %) |     71709 | 71,703 (99.99 %) | Orca-Math-200k 128,691, MetaMathQA 5,196 |
| synthetic_math      |    121514 | 3,031 (2.49 %)    |     88626 | 976 (1.10 %)     | MetaMathQA 2,944, UltraInteract 83       |
| olympiads           |     71196 | 3 (0.00 %)        |     63544 | 3 (0.00 %)       | MetaMathQA 3                             |
| aops_forum          |     12858 | 164 (1.28 %)      |     12593 | 126 (1.00 %)     | UltraInteract 93, MetaMathQA 71          |
| cn_contest          |      9815 | 1 (0.01 %)        |      8614 | 1 (0.01 %)       | MetaMathQA 1                             |
| metamath            |      8398 | 8,398 (100.00 %)  |      5791 | 5,791 (100.00 %) | MetaMathQA 8,392, Orca-Math-200k 6       |
| inequalities        |       881 | 0 (0.00 %)        |       709 | 0 (0.00 %)       |                                          |
| amc_aime            |       767 | 170 (22.16 %)     |       700 | 136 (19.43 %)    | UltraInteract 105, MetaMathQA 65         |
| olympiads_ref       |       660 | 0 (0.00 %)        |       553 | 0 (0.00 %)       |                                          |
| number_theory       |       530 | 0 (0.00 %)        |       512 | 0 (0.00 %)       |                                          |

![By sub-domain](figures/by_sub_domain.png)

## 3. By sub-domain (rows that are exact / near-identical)

|                                         |   v1 pool: rows | v1 pool: copies   |   v1 pool: very similar |   v2 refined pool: rows | v2 refined pool: copies   |   v2 refined pool: very similar |
|:----------------------------------------|----------------:|:------------------|------------------------:|------------------------:|:--------------------------|--------------------------------:|
| ('coding', 'kodcode')                   |         172,655 | 1 (0.00 %)        |                   2,600 |                 131,479 | 1 (0.00 %)                |                             799 |
| ('coding', 'magicoder')                 |          74,786 | 0 (0.00 %)        |                      37 |                  74,391 | 0 (0.00 %)                |                              33 |
| ('coding', 'tulu_personas_code')        |          34,941 | 1 (0.00 %)        |                     261 |                  34,159 | 1 (0.00 %)                |                             192 |
| ('formal_structured', 'lean')           |          94,884 | 0 (0.00 %)        |                       0 |                  87,881 | 0 (0.00 %)                |                               0 |
| ('formal_structured', 'sql')            |          82,795 | 0 (0.00 %)        |                       0 |                  74,784 | 0 (0.00 %)                |                               0 |
| ('formal_structured', 'tikz')           |         366,756 | 0 (0.00 %)        |                       1 |                  80,025 | 0 (0.00 %)                |                               0 |
| ('general_chat', 'advice_seeking')      |          33,201 | 0 (0.00 %)        |                      30 |                  32,760 | 0 (0.00 %)                |                              30 |
| ('general_chat', 'brainstorming')       |           4,843 | 0 (0.00 %)        |                       7 |                   4,836 | 0 (0.00 %)                |                               7 |
| ('general_chat', 'creative_writing')    |           4,213 | 0 (0.00 %)        |                       1 |                   4,181 | 0 (0.00 %)                |                               1 |
| ('general_chat', 'data_analysis')       |           9,520 | 0 (0.00 %)        |                      10 |                   9,362 | 0 (0.00 %)                |                              10 |
| ('general_chat', 'editing')             |           4,994 | 0 (0.00 %)        |                      14 |                   4,994 | 0 (0.00 %)                |                              14 |
| ('general_chat', 'information_seeking') |          88,199 | 26 (0.03 %)       |                     287 |                  87,751 | 24 (0.03 %)               |                             283 |
| ('general_chat', 'planning')            |          11,047 | 0 (0.00 %)        |                      15 |                  10,983 | 0 (0.00 %)                |                              15 |
| ('general_chat', 'reasoning')           |          21,815 | 1 (0.00 %)        |                      71 |                  21,747 | 0 (0.00 %)                |                              65 |
| ('general_chat', 'tulu_persona_if')     |          26,956 | 0 (0.00 %)        |                      31 |                  26,852 | 0 (0.00 %)                |                              31 |
| ('math', 'algebra')                     |         282,420 | 108,504 (38.42 %) |                  12,235 |                 196,225 | 56,136 (28.61 %)          |                           6,497 |
| ('math', 'calculus')                    |          14,091 | 47 (0.33 %)       |                     107 |                   7,579 | 36 (0.47 %)               |                              56 |
| ('math', 'combinatorics')               |          38,427 | 4,560 (11.87 %)   |                   3,323 |                  31,392 | 2,599 (8.28 %)            |                           1,978 |
| ('math', 'geometry')                    |          78,589 | 9,048 (11.51 %)   |                   5,649 |                  60,463 | 4,542 (7.51 %)            |                           2,991 |
| ('math', 'inequalities')                |          11,582 | 319 (2.75 %)      |                     441 |                   8,778 | 173 (1.97 %)              |                             259 |
| ('math', 'logic_and_puzzles')           |          19,029 | 11,694 (61.45 %)  |                     112 |                  14,215 | 7,628 (53.66 %)           |                              63 |
| ('math', 'number_theory')               |          46,682 | 7,386 (15.82 %)   |                   3,361 |                  38,590 | 4,871 (12.62 %)           |                           2,115 |
| ('math', 'other')                       |           6,211 | 4,106 (66.11 %)   |                      35 |                   4,700 | 2,757 (58.66 %)           |                              28 |
| ('persona_roleplay', 'opencharacter')   |         183,171 | 3,723 (2.03 %)    |                   3,921 |                 166,000 | 3,467 (2.09 %)            |                           3,591 |
| ('science', 'biology')                  |          50,028 | 6 (0.01 %)        |                      34 |                  41,856 | 5 (0.01 %)                |                              30 |
| ('science', 'chemistry')                |          28,431 | 1 (0.00 %)        |                      20 |                  17,129 | 1 (0.01 %)                |                               9 |
| ('science', 'cs')                       |          16,788 | 1 (0.01 %)        |                      58 |                  11,847 | 1 (0.01 %)                |                              39 |
| ('science', 'economics')                |           1,123 | 0 (0.00 %)        |                       0 |                     751 | 0 (0.00 %)                |                               0 |
| ('science', 'math')                     |          58,268 | 9 (0.02 %)        |                     372 |                  31,790 | 4 (0.01 %)                |                             117 |
| ('science', 'medicine')                 |          76,107 | 1 (0.00 %)        |                      12 |                  58,861 | 1 (0.00 %)                |                              12 |
| ('science', 'physics')                  |          38,966 | 2 (0.01 %)        |                      31 |                  17,767 | 2 (0.01 %)                |                              12 |

## 4. Source collisions (our source × PerfectBlend source)

Rows of each of our sources that are exact or near-identical copies, by the PerfectBlend source of the matched prompt.

**v1 pool**

| source_dataset                                  |   Evol-CodeAlpaca |   LMSYS-Arena-55k |   MetaMathQA |   Orca-Math-200k |   UltraChat-200k |   UltraFeedback |   UltraInteract |   total |
|:------------------------------------------------|------------------:|------------------:|-------------:|-----------------:|-----------------:|----------------:|----------------:|--------:|
| AI-MO/NuminaMath-1.5                            |                 0 |                 1 |        16681 |           128701 |                0 |               0 |             281 |  145664 |
| xywang1/OpenCharacter                           |                 6 |                48 |          722 |                6 |               37 |            2903 |               1 |    3723 |
| MegaScience/TextbookReasoning                   |                 0 |                 8 |            5 |                2 |                4 |               0 |               1 |      20 |
| Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered |                 0 |                 4 |            0 |                0 |                6 |               8 |               0 |      18 |
| Magpie-Align/Magpie-Llama-3.1-Pro-500K-Filtered |                 0 |                 1 |            0 |                0 |                8 |               0 |               0 |       9 |
| KodCode/KodCode-V1                              |                 0 |                 0 |            0 |                0 |                0 |               0 |               1 |       1 |
| allenai/tulu-3-sft-personas-code                |                 0 |                 1 |            0 |                0 |                0 |               0 |               0 |       1 |

**v2 refined pool**

| source_dataset                                  |   Evol-CodeAlpaca |   LMSYS-Arena-55k |   MetaMathQA |   Orca-Math-200k |   UltraChat-200k |   UltraFeedback |   UltraInteract |   total |
|:------------------------------------------------|------------------:|------------------:|-------------:|-----------------:|-----------------:|----------------:|----------------:|--------:|
| AI-MO/NuminaMath-1.5                            |                 0 |                 0 |         9927 |            68637 |                0 |               0 |             178 |   78742 |
| xywang1/OpenCharacter                           |                 6 |                44 |          691 |                6 |               33 |            2686 |               1 |    3467 |
| Magpie-Align/Magpie-Llama-3.1-Pro-300K-Filtered |                 0 |                 4 |            0 |                0 |                6 |               7 |               0 |      17 |
| MegaScience/TextbookReasoning                   |                 0 |                 7 |            2 |                1 |                3 |               0 |               1 |      14 |
| Magpie-Align/Magpie-Llama-3.1-Pro-500K-Filtered |                 0 |                 0 |            0 |                0 |                7 |               0 |               0 |       7 |
| KodCode/KodCode-V1                              |                 0 |                 0 |            0 |                0 |                0 |               0 |               1 |       1 |
| allenai/tulu-3-sft-personas-code                |                 0 |                 1 |            0 |                0 |                0 |               0 |               0 |       1 |

![Source collisions](figures/source_collisions.png)

## 5. PerfectBlend side: how much of each PerfectBlend source is in our data

Distinct PerfectBlend prompts that have an exact or near-identical copy among our rows.

|                 |   distinct PB prompts | v1 pool           | v2 refined pool   |
|:----------------|----------------------:|:------------------|:------------------|
| Orca-Math-200k  |               190,086 | 128,699 (67.71 %) | 68,640 (36.11 %)  |
| MetaMathQA      |               145,265 | 15,283 (10.52 %)  | 10,138 (6.98 %)   |
| UltraFeedback   |                62,721 | 1,522 (2.43 %)    | 1,520 (2.42 %)    |
| UltraInteract   |                80,966 | 226 (0.28 %)      | 180 (0.22 %)      |
| LMSYS-Arena-55k |                50,282 | 41 (0.08 %)       | 38 (0.08 %)       |
| UltraChat-200k  |               206,860 | 35 (0.02 %)       | 35 (0.02 %)       |
| Evol-CodeAlpaca |               111,270 | 3 (0.00 %)        | 3 (0.00 %)        |
| AutoIF-61k      |                38,528 | 0 (0.00 %)        | 0 (0.00 %)        |

Nearest pool row for every distinct PerfectBlend prompt (v1 pool), share with cosine ≥ 0.90 / ≥ 0.95:

|                 | cos ≥ 0.90 / ≥ 0.95   |
|:----------------|:----------------------|
| Orca-Math-200k  | 88.0% / 79.3%         |
| UltraFeedback   | 3.0% / 2.4%           |
| AutoIF-61k      | 0.3% / 0.0%           |
| MetaMathQA      | 82.0% / 44.5%         |
| LMSYS-Arena-55k | 1.2% / 0.2%           |
| UltraChat-200k  | 0.6% / 0.1%           |
| UltraInteract   | 31.7% / 8.3%          |
| Evol-CodeAlpaca | 0.5% / 0.0%           |

![PerfectBlend side](figures/pb_side.png)

![Similarity](figures/similarity_hist.png)

## 6. What the v2 refinement did to the overlap

| domain            |   v1 rows |   v1 copies | v1 share   |   v2 rows |   v2 copies | v2 share   | copies kept from v1   |
|:------------------|----------:|------------:|:-----------|----------:|------------:|:-----------|:----------------------|
| general_chat      |    204788 |          27 | 0.01 %     |    203466 |          24 | 0.01 %     | 88.89 %               |
| math              |    497031 |      145664 | 29.31 %    |    361942 |       78742 | 21.76 %    | 54.06 %               |
| coding            |    282382 |           2 | 0.00 %     |    240029 |           2 | 0.00 %     | 100.00 %              |
| science           |    269711 |          20 | 0.01 %     |    180001 |          14 | 0.01 %     | 70.00 %               |
| persona_roleplay  |    183171 |        3723 | 2.03 %     |    166000 |        3467 | 2.09 %     | 93.12 %               |
| formal_structured |    544435 |           0 | 0.00 %     |    242690 |           0 | 0.00 %     | –                     |

v2 did not target PerfectBlend: overlap falls in proportion to how much of each domain was cut, plus the orca_math cap (math) and the copy deletion; it is not removed.

## 7. What it means for the dataset

- **Math is the only real overlap.** 78,742 of 82,249 v2 copies are math, and 77,494 of those come from NuminaMath's `orca_math` and `metamath` sources, which are re-distributions of Orca-Math-200k and MetaMathQA (both in PerfectBlend). Virtually every row (99.99 %) of those two sources has a copy in PerfectBlend.
- Dropping `orca_math` + `metamath` from v2 removes 77,500 math rows (math 361,942 → 284,442) and leaves 1,248 math copies (mostly `synthetic_math` rewrites of MetaMathQA problems and AMC/AIME problems also in UltraInteract).
- **Role-play:** 3,467 OpenCharacter questions (2.09 %) are Alpaca / LIMA-style instructions that also appear in UltraFeedback; in our data they are asked to a character, so the expected answer differs from PerfectBlend's.
- **General chat, coding, science, formal:** essentially disjoint (≤ 0.01 % copies). Coding has 0.4 % 'very similar' rows (TACO / Codewars-style problems that UltraInteract also uses, rewritten by KodCode); the 'very similar' band is a loose signal for code (embeddings pair unrelated competitive-programming statements at 0.90–0.94, see `examples.md`).
- **Side finding:** a handful of rows are refusals or non-prompts (e.g. 2 tulu-code rows whose prompt is "I'm sorry, I can't assist with that request.").

## 8. Method

- PerfectBlend prompt = first human turn of each conversation (87 % are single-turn in a 200K sample); duplicates inside PerfectBlend (535K repeated prompts, mostly MetaMathQA / UltraInteract with several answers per question) are counted once on the PerfectBlend side.
- Our side: the content text used throughout the pipeline (question for role-play / SQL, description for TikZ, statement for Lean, the prompt elsewhere); exact matches are also checked on the full templated prompt.
- **exact**: lower-cased, whitespace-collapsed text equal. **exact_loose**: equal after keeping only letters and digits. **near_identical**: nearest PerfectBlend prompt by Qwen3-Embedding-0.6B cosine ≥ 0.95 *and* word-3-gram Jaccard ≥ 0.5 — the same rule the dataset build uses to delete copies. **very_similar**: cosine ≥ 0.90 (same task or topic, different wording). **related**: 0.85–0.90.
- Embeddings: same model and settings as the dataset build (≤ 512 tokens, no instruction, normalised); exact top-5 cosine search of every pool row against all distinct PerfectBlend prompts on GPU 0.
- The v2 refined pool is a subset of the v1 pool, so its numbers are the same rows restricted to v2.

Examples per category and domain: `examples.md`. Tables (CSV): `tables/`.
