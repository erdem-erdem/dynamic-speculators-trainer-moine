# REPORT — multi-domain English prompt dataset

Mix `default` → `data/final/default/` (scale 1.0, seed 1234). Measurements below are from the pipeline outputs; see DECISIONS.md for every deviation and open item.

## 1. Final counts per (domain, sub_domain)

|                                         |   train |   validation |   test |   total |   prompt_tok_mean |   prompt_tok_median |   resp_tok_mean |   resp_tok_median | content_type                           |
|:----------------------------------------|--------:|-------------:|-------:|--------:|------------------:|--------------------:|----------------:|------------------:|:---------------------------------------|
| ('coding', 'kodcode')                   |   70667 |         1000 |   1000 |   72667 |               341 |                 303 |             207 |               183 | function_signature, library_docs, none |
| ('coding', 'magicoder')                 |   70000 |          673 |    673 |   71346 |               273 |                 257 |             235 |               219 | seed_snippet                           |
| ('coding', 'tulu_personas_code')        |   22000 |          327 |    327 |   22654 |               249 |                 239 |             134 |                79 | persona                                |
| ('formal_structured', 'lean')           |   51550 |         2000 |   2000 |   55550 |               251 |                 238 |             381 |               331 | formal_statement                       |
| ('formal_structured', 'sql')            |   51566 |         2000 |   2000 |   55566 |              1606 |                1582 |             583 |               567 | schema                                 |
| ('formal_structured', 'tikz')           |   51550 |         2000 |   2000 |   55550 |               252 |                 238 |             920 |               398 | figure_description                     |
| ('general_chat', 'advice_seeking')      |   26430 |          322 |    322 |   27074 |                90 |                  63 |             550 |               576 | none                                   |
| ('general_chat', 'brainstorming')       |    3874 |           44 |     44 |    3962 |               114 |                  72 |             570 |               596 | none                                   |
| ('general_chat', 'creative_writing')    |    3347 |           42 |     41 |    3430 |               181 |                 100 |             536 |               532 | none                                   |
| ('general_chat', 'data_analysis')       |    7528 |           99 |     99 |    7726 |               158 |                  98 |             536 |               509 | none                                   |
| ('general_chat', 'editing')             |    4002 |           56 |     56 |    4114 |               155 |                  85 |             410 |               399 | none                                   |
| ('general_chat', 'information_seeking') |   69989 |          824 |    823 |   71636 |                63 |                  39 |             450 |               455 | none                                   |
| ('general_chat', 'planning')            |    8763 |          119 |    119 |    9001 |               118 |                  69 |             587 |               598 | none                                   |
| ('general_chat', 'reasoning')           |   17238 |          233 |    232 |   17703 |               119 |                  84 |             443 |               421 | none                                   |
| ('general_chat', 'tulu_persona_if')     |   21496 |          261 |    264 |   22021 |                68 |                  63 |             313 |               270 | none                                   |
| ('math', 'algebra')                     |   88727 |         1101 |   1100 |   90928 |                81 |                  68 |             331 |               287 | none                                   |
| ('math', 'calculus')                    |    4529 |           59 |     59 |    4647 |                84 |                  70 |             517 |               417 | none                                   |
| ('math', 'combinatorics')               |   13303 |          164 |    163 |   13630 |                92 |                  76 |             393 |               308 | none                                   |
| ('math', 'geometry')                    |   26397 |          326 |    325 |   27048 |                89 |                  76 |             402 |               337 | none                                   |
| ('math', 'inequalities')                |    3793 |           51 |     50 |    3894 |                77 |                  66 |             382 |               305 | none                                   |
| ('math', 'logic_and_puzzles')           |    7132 |           76 |     75 |    7283 |                90 |                  72 |             247 |               178 | none                                   |
| ('math', 'number_theory')               |   16461 |          199 |    198 |   16858 |                69 |                  57 |             393 |               312 | none                                   |
| ('math', 'other')                       |    2325 |           24 |     30 |    2379 |                94 |                  63 |             273 |               190 | none                                   |
| ('persona_roleplay', 'opencharacter')   |  162666 |         2000 |   2000 |  166666 |               369 |                 365 |             388 |               385 | persona                                |
| ('science', 'biology')                  |   40667 |          500 |    500 |   41667 |                32 |                  29 |             316 |               212 | none                                   |
| ('science', 'chemistry')                |   24818 |          260 |    259 |   25337 |                70 |                  51 |             379 |               299 | none                                   |
| ('science', 'cs')                       |   14893 |          278 |    278 |   15449 |                86 |                  67 |             404 |               360 | none                                   |
| ('science', 'economics')                |     973 |           18 |     18 |    1009 |                83 |                  59 |             315 |               266 | none                                   |
| ('science', 'math')                     |    8134 |          100 |    100 |    8334 |                89 |                  74 |             465 |               414 | none                                   |
| ('science', 'medicine')                 |   40667 |          500 |    500 |   41667 |                38 |                  33 |             342 |               244 | none                                   |
| ('science', 'physics')                  |   32515 |          344 |    345 |   33204 |                93 |                  79 |             500 |               419 | none                                   |

Per domain:

| domain            |   train |   validation |   test |   total |
|:------------------|--------:|-------------:|-------:|--------:|
| coding            |  162667 |         2000 |   2000 |  166667 |
| formal_structured |  154666 |         6000 |   6000 |  166666 |
| general_chat      |  162667 |         2000 |   2000 |  166667 |
| math              |  162667 |         2000 |   2000 |  166667 |
| persona_roleplay  |  162666 |         2000 |   2000 |  166666 |
| science           |  162667 |         2000 |   2000 |  166667 |

**Total rows: 1,000,000**

Leak check (MinHash, Jaccard ≥ 0.8 across splits): `{"cross_split_pairs": 0, "train_rows_removed": 0, "val_test_pairs": 0}`

## 2. Funnel per source unit (rows after each filter)

### datikz_v4

| step | rows |
|---|---:|
| raw | 427,753 |
| drop sources ['synthetic'] | 414,723 |
| description >= 25 words | 414,602 |
| exact dedup code | 410,807 |
| exact dedup description | 403,992 |
| code >= 150 tokens | 369,720 |
| stage2_out | 369,720 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 369,579 |
| quality (5..6000 tokens, text) | 369,579 |
| short-answer rules (E1/E2/E3) | 369,579 |

Removed by rule: script_removed 137, script_mostly_greek_cyrillic 4, quality_short 0, quality_long 0, quality_nontext 0, E1 0, E2 0, E3 0

### kodcode

| step | rows |
|---|---:|
| raw (train files; use_with_caution excluded) | 484,097 |
| drop subsets ['Filter', 'Prefill', 'Evol'] | 351,543 |
| one style per seed question (rotated) | 172,837 |
| stage2_out | 172,837 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 172,717 |
| quality (5..6000 tokens, text) | 172,717 |
| safety (harmful-intent regex) | 172,717 |
| short-answer rules (E1/E2/E3) | 172,681 |

Removed by rule: script_removed 113, script_mostly_greek_cyrillic 7, quality_short 0, quality_long 0, quality_nontext 0, safety 0, E1 0, E2 0, E3 36

### lean_workbook

| step | rows |
|---|---:|
| raw (both splits) | 140,214 |
| formal statement non-empty | 140,214 |
| exact dedup formal statement (name-normalized) | 105,045 |
| stage2_out | 105,045 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 105,045 |
| quality (5..6000 tokens, text) | 105,045 |
| short-answer rules (E1/E2/E3) | 105,045 |

Removed by rule: script_removed 0, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 0, E1 0, E2 0, E3 0

### magicoder_oss

| step | rows |
|---|---:|
| raw | 75,197 |
| problem non-empty | 75,197 |
| stage2_out | 75,197 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 74,824 |
| quality (5..6000 tokens, text) | 74,824 |
| safety (harmful-intent regex) | 74,824 |
| short-answer rules (E1/E2/E3) | 74,823 |

Removed by rule: script_removed 373, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 0, safety 0, E1 0, E2 0, E3 1

### magpie

| step | rows |
|---|---:|
| magpie_300k: raw | 300,000 |
| magpie_500k: raw | 500,000 |
| magpie_500k: new vs 300k (exact prompt) | 237,717 |
| union | 537,717 |
| language field == EN | 526,521 |
| task_category not null | 526,388 |
| drop Math/Coding/Role playing | 195,149 |
| input_quality in keep list | 195,149 |
| llama_guard_2 not unsafe | 187,899 |
| repeat_count <= 0 | 186,932 |
| stage2_out | 186,932 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 186,394 |
| quality (5..6000 tokens, text) | 186,391 |
| safety (harmful-intent regex) | 186,389 |
| short-answer rules (E1/E2/E3) | 177,850 |

Removed by rule: script_removed 538, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 3, safety 2, E1 910, E2 6,530, E3 1,099

### numinamath

| step | rows |
|---|---:|
| raw | 896,215 |
| question_type == math-word-problem | 631,522 |
| problem_is_valid == Yes | 609,543 |
| solution_is_valid == Yes | 584,752 |
| concrete answer | 549,278 |
| not hidden-MCQ (letter answer) | 548,147 |
| no missing-figure reference | 537,717 |
| not one-step arithmetic | 537,664 |
| problem >= 40 chars | 532,875 |
| stage2_out | 532,875 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 531,363 |
| quality (5..6000 tokens, text) | 531,363 |
| short-answer rules (E1/E2/E3) | 529,592 |

Removed by rule: script_removed 1,499, script_mostly_greek_cyrillic 13, quality_short 0, quality_long 0, quality_nontext 0, E1 303, E2 1,468, E3 0

### opencharacter

| step | rows |
|---|---:|
| raw (Synthetic-Dialogue) | 306,140 |
| drop code-related questions | 300,758 |
| question/profile non-empty | 300,758 |
| <= 2 chars/question, <= 12 pairs/char | 192,844 |
| stage2_out | 192,844 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 191,342 |
| quality (5..6000 tokens, text) | 191,338 |
| safety (harmful-intent regex) | 191,334 |
| short-answer rules (E1/E2/E3) | 183,195 |

Removed by rule: script_removed 397, script_mostly_greek_cyrillic 1,105, quality_short 0, quality_long 0, quality_nontext 4, safety 4, E1 840, E2 4,680, E3 2,619

### synsql

| step | rows |
|---|---:|
| raw | 2,544,390 |
| schema present | 2,544,376 |
| question non-empty | 2,544,376 |
| <= 5 rows per db (style round-robin) | 82,862 |
| stage2_out | 82,862 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 82,795 |
| quality (5..6000 tokens, text) | 82,795 |
| short-answer rules (E1/E2/E3) | 82,795 |

Removed by rule: script_removed 67, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 0, E1 0, E2 0, E3 0

### textbookreasoning

| step | rows |
|---|---:|
| raw | 651,840 |
| math subject limited to a 60,000 pool | 287,126 |
| question non-empty | 287,126 |
| stage2_out | 287,126 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 287,125 |
| quality (5..6000 tokens, text) | 287,104 |
| short-answer rules (E1/E2/E3) | 270,824 |

Removed by rule: script_removed 1, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 21, E1 637, E2 15,643, E3 132,322, E3_to_reserve_tier1 49,557, E3_to_reserve_tier2 82,765

### tulu_personas_code

| step | rows |
|---|---:|
| raw | 34,999 |
| stage2_out | 34,999 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 34,950 |
| quality (5..6000 tokens, text) | 34,950 |
| safety (harmful-intent regex) | 34,950 |
| short-answer rules (E1/E2/E3) | 34,944 |

Removed by rule: script_removed 49, script_mostly_greek_cyrillic 0, quality_short 0, quality_long 0, quality_nontext 0, safety 0, E1 0, E2 0, E3 6

### tulu_personas_if

| step | rows |
|---|---:|
| raw | 29,980 |
| drop multilingual-instruction rows | 28,642 |
| stage2_out | 28,642 |
| script filter (no CJK/Arabic/Indic/..., not mostly Greek/Cyrillic) | 28,609 |
| quality (5..6000 tokens, text) | 28,609 |
| safety (harmful-intent regex) | 28,609 |
| short-answer rules (E1/E2/E3) | 26,956 |

Removed by rule: script_removed 32, script_mostly_greek_cyrillic 1, quality_short 0, quality_long 0, quality_nontext 0, safety 0, E1 275, E2 19, E3 1,359

## 3. Deduplication

Input 2,028,284 → output 1,981,518.

|                                  |   exact_prompt_removed |   exact_dedup_text_removed |   near_within_removed |   near_cross_domain_removed |   pool_after_dedup |
|:---------------------------------|-----------------------:|---------------------------:|----------------------:|----------------------------:|-------------------:|
| coding/kodcode                   |                      2 |                          0 |                    24 |                           0 |             172655 |
| coding/magicoder                 |                      0 |                          0 |                    37 |                           0 |              74786 |
| coding/tulu_personas_code        |                      3 |                          0 |                     0 |                           0 |              34941 |
| formal_structured/lean           |                      0 |                          0 |                 10161 |                           0 |              94884 |
| formal_structured/sql            |                      0 |                          0 |                     0 |                           0 |              82795 |
| formal_structured/tikz           |                      0 |                          0 |                  2823 |                           0 |             366756 |
| general_chat/advice_seeking      |                      0 |                          0 |                     0 |                           0 |              33201 |
| general_chat/brainstorming       |                      0 |                          0 |                     0 |                           0 |               4843 |
| general_chat/creative_writing    |                      0 |                          0 |                     0 |                           0 |               4213 |
| general_chat/data_analysis       |                      0 |                          0 |                     0 |                           0 |               9520 |
| general_chat/editing             |                      0 |                          0 |                     0 |                           0 |               4994 |
| general_chat/information_seeking |                      4 |                          0 |                     7 |                           7 |              88199 |
| general_chat/planning            |                      0 |                          0 |                     0 |                           0 |              11047 |
| general_chat/reasoning           |                      0 |                          0 |                     0 |                           0 |              21815 |
| general_chat/tulu_persona_if     |                      0 |                          0 |                     0 |                           0 |              26956 |
| math/algebra                     |                   1167 |                          0 |                 18500 |                          75 |             282420 |
| math/calculus                    |                      6 |                          0 |                   432 |                           8 |              14091 |
| math/combinatorics               |                     52 |                          0 |                  2139 |                          44 |              38427 |
| math/geometry                    |                     83 |                          0 |                  3677 |                          10 |              78589 |
| math/inequalities                |                     30 |                          0 |                   763 |                          33 |              11582 |
| math/logic_and_puzzles           |                    445 |                          0 |                  1053 |                          10 |              19029 |
| math/number_theory               |                     51 |                          0 |                  3292 |                          57 |              46682 |
| math/other                       |                    148 |                          0 |                   474 |                          12 |               6211 |
| persona_roleplay/opencharacter   |                      0 |                          0 |                    22 |                           2 |             183171 |
| science/biology                  |                    190 |                          0 |                    76 |                           1 |              50028 |
| science/chemistry                |                    107 |                          0 |                   122 |                           4 |              28431 |
| science/cs                       |                     22 |                          0 |                    31 |                           1 |              16788 |
| science/economics                |                      1 |                          0 |                     0 |                           0 |               1123 |
| science/math                     |                     41 |                          0 |                    71 |                          13 |              58268 |
| science/medicine                 |                    189 |                          0 |                   104 |                           1 |              76107 |
| science/physics                  |                     59 |                          0 |                    79 |                           1 |              38966 |

Cross-domain examples: `audit/dedup_cross_domain_examples.jsonl`.

## 4. Label distributions (all splits)

**coding**: kodcode 72,667 (43.6%), magicoder 71,346 (42.8%), tulu_personas_code 22,654 (13.6%)

**formal_structured**: sql 55,566 (33.3%), tikz 55,550 (33.3%), lean 55,550 (33.3%)

  formal_structured source/complexity: arxiv 24,998, tex 20,155, Complex 18,903, Moderate 17,247, Highly Complex 13,865, github 10,397, Simple 5,551

**general_chat**: information_seeking 71,636 (43.0%), advice_seeking 27,074 (16.2%), tulu_persona_if 22,021 (13.2%), reasoning 17,703 (10.6%), planning 9,001 (5.4%), data_analysis 7,726 (4.6%), editing 4,114 (2.5%), brainstorming 3,962 (2.4%), creative_writing 3,430 (2.1%)

**math**: algebra 90,928 (54.6%), geometry 27,048 (16.2%), number_theory 16,858 (10.1%), combinatorics 13,630 (8.2%), logic_and_puzzles 7,283 (4.4%), calculus 4,647 (2.8%), inequalities 3,894 (2.3%), other 2,379 (1.4%)

  math source/complexity: cn_k12 41,667, orca_math 41,590, synthetic_math 40,450, olympiads 29,552, aops_forum 5,636, cn_contest 3,995, metamath 2,711, inequalities 311, amc_aime 289, olympiads_ref 237, number_theory 229

**persona_roleplay**: opencharacter 166,666 (100.0%)

**science**: biology 41,667 (25.0%), medicine 41,667 (25.0%), physics 33,204 (19.9%), chemistry 25,337 (15.2%), cs 15,449 (9.3%), math 8,334 (5.0%), economics 1,009 (0.6%)

## 5. `sample_order` prefix check (sub_domain counts of the first N rows per domain)

- train / **coding** — N=1000: kodcode 435, magicoder 430, tulu_personas_code 135 | N=4000: kodcode 1737, magicoder 1722, tulu_personas_code 541 | N=10000: kodcode 4345, magicoder 4303, tulu_personas_code 1352
- train / **formal_structured** — N=1000: lean 334, sql 333, tikz 333 | N=4000: lean 1334, sql 1333, tikz 1333 | N=10000: sql 3334, tikz 3333, lean 3333
- train / **general_chat** — N=1000: information_seeking 430, advice_seeking 163, tulu_persona_if 132, reasoning 106, planning 54, data_analysis 46, brainstorming 24, editing 24, creative_writing 21 | N=4000: information_seeking 1721, advice_seeking 650, tulu_persona_if 529, reasoning 424, planning 216, data_analysis 185, editing 98, brainstorming 95, creative_writing 82 | N=10000: information_seeking 4302, advice_seeking 1625, tulu_persona_if 1322, reasoning 1060, planning 539, data_analysis 462, editing 246, brainstorming 238, creative_writing 206
- train / **math** — N=1000: algebra 545, geometry 162, number_theory 101, combinatorics 82, logic_and_puzzles 44, calculus 27, inequalities 24, other 15 | N=4000: algebra 2182, geometry 649, number_theory 404, combinatorics 328, logic_and_puzzles 175, calculus 112, inequalities 93, other 57 | N=10000: algebra 5454, geometry 1623, number_theory 1012, combinatorics 818, logic_and_puzzles 439, calculus 278, inequalities 233, other 143
- train / **persona_roleplay** — N=1000: opencharacter 1000 | N=4000: opencharacter 4000 | N=10000: opencharacter 10000
- train / **science** — N=1000: biology 250, medicine 250, physics 200, chemistry 153, cs 91, math 50, economics 6 | N=4000: biology 1000, medicine 1000, physics 799, chemistry 611, cs 366, math 200, economics 24 | N=10000: biology 2500, medicine 2500, physics 1999, chemistry 1526, cs 915, math 500, economics 60

- validation / **coding** — N=500: kodcode 250, magicoder 168, tulu_personas_code 82 | N=1000: kodcode 499, magicoder 337, tulu_personas_code 164
- validation / **formal_structured** — N=500: sql 167, tikz 167, lean 166 | N=1000: tikz 334, lean 333, sql 333
- validation / **general_chat** — N=500: information_seeking 207, advice_seeking 81, tulu_persona_if 65, reasoning 58, planning 30, data_analysis 24, editing 14, brainstorming 11, creative_writing 10 | N=1000: information_seeking 413, advice_seeking 161, tulu_persona_if 130, reasoning 117, planning 59, data_analysis 49, editing 28, brainstorming 22, creative_writing 21
- validation / **math** — N=500: algebra 275, geometry 81, number_theory 50, combinatorics 41, logic_and_puzzles 19, calculus 15, inequalities 13, other 6 | N=1000: algebra 551, geometry 163, number_theory 100, combinatorics 82, logic_and_puzzles 38, calculus 29, inequalities 25, other 12
- validation / **persona_roleplay** — N=500: opencharacter 500 | N=1000: opencharacter 1000
- validation / **science** — N=500: medicine 125, biology 124, physics 86, cs 70, chemistry 65, math 25, economics 5 | N=1000: medicine 250, biology 250, physics 172, cs 139, chemistry 130, math 50, economics 9

## 6. Magpie task_category distribution (guide §5.1 step 0)

| task_category       |   300k_all |   300k_after_drop |   500k_all |   500k_after_drop |   500k_after_drop_new_vs_300k |
|:--------------------|-----------:|------------------:|-----------:|------------------:|------------------------------:|
| __TOTAL__           |     300000 |            156729 |     500000 |            172629 |                         40228 |
| Math                |     118343 |                 0 |     263635 |                 0 |                             0 |
| Information seeking |      71738 |             71738 |      93687 |             93687 |                         27253 |
| Advice seeking      |      33430 |             33430 |      31525 |             31525 |                          2421 |
| Coding & Debugging  |      22880 |                 0 |      61596 |                 0 |                             0 |
| Reasoning           |      19033 |             19033 |      20960 |             20960 |                          5932 |
| Planning            |      10785 |             10785 |       9034 |              9034 |                           950 |
| Data analysis       |       9355 |              9355 |       7484 |              7484 |                          1404 |
| Brainstorming       |       4547 |              4547 |       3747 |              3747 |                           376 |
| Editing             |       3896 |              3896 |       3487 |              3487 |                          1401 |
| Creative writing    |       3830 |              3830 |       2615 |              2615 |                           471 |
| Role playing        |       2048 |                 0 |       2140 |                 0 |                             0 |
| <null>              |        115 |               115 |         90 |                90 |                            20 |

Also `audit/magpie_category_distribution.csv`.

## 7. Unresolved items / limitations

See DECISIONS.md (Open questions, Limitations). Key limitation: no generation, so response lengths are not measured; long outputs are enforced by evidence-based short-answer elimination (§7) and templates (§6).
