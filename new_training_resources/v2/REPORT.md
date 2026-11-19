# v2 REPORT — refined subsets of the v1 pool

Measured from the pipeline outputs (`scripts/v2/p6_report.py`). Recipe: `v2/config_v2.yaml`; steps: `v2/PROGRESS.md`. v1 outputs are unchanged.

## 1. Rows per domain

| domain            |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:------------------|----------:|------------------:|------------------:|---------------------:|
| coding            |    282382 |            240029 |            166667 |               166667 |
| formal_structured |    544435 |            242690 |            166666 |               166666 |
| general_chat      |    204788 |            203466 |            166667 |               166667 |
| math              |    497031 |            361942 |            166667 |               166667 |
| persona_roleplay  |    183171 |            166000 |            166666 |               166000 |
| science           |    269711 |            180001 |            166667 |               166667 |
| **total**         |   1981518 |           1394128 |           1000000 |               999334 |

v2 validation / test (from the refined pool): coding 3,000 / 3,000, formal_structured 3,000 / 3,000, general_chat 3,000 / 3,000, math 3,000 / 3,000, persona_roleplay 3,000 / 3,000, science 3,000 / 3,000 (formal: 1,000 / 1,000 per sub-domain).

## 2. v2 funnel per domain (refined pool)

|                   |   v1_pool |   after_ood |   after_copy_dedup |   after_opener_cap |   removed_as_holdout_neighbours |   train |   refined_total |
|:------------------|----------:|------------:|-------------------:|-------------------:|--------------------------------:|--------:|----------------:|
| general_chat      |    204788 |      204787 |             204718 |             203483 |                              17 |  197466 |          203466 |
| math              |    497031 |      497009 |             394970 |             382636 |                             819 |  355942 |          361942 |
| coding            |    282382 |      281909 |             274924 |             274924 |                            2597 |  234029 |          240029 |
| science           |    269711 |      269705 |             265670 |             258964 |                             178 |  174001 |          180001 |
| persona_roleplay  |    183171 |      183167 |             180443 |             174782 |                            5692 |  160000 |          166000 |
| formal_structured |    544435 |      544432 |             521570 |             509901 |                            8787 |  236690 |          242690 |

Science train reserve share: 26.4% (tiers {'0': 128043, '1': 45958}); v1 1M: 32 %.

Role-play: 95,341 question groups, 19,963 characters; caps used: <= 4 characters per question group, <= 12 rows per character.

## 3. Sub-domain shares inside each domain

|                                         |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:----------------------------------------|----------:|------------------:|------------------:|---------------------:|
| ('coding', 'kodcode')                   |      61.1 |              54.8 |              43.6 |                 47.9 |
| ('coding', 'magicoder')                 |      26.5 |              31   |              42.8 |                 35.3 |
| ('coding', 'tulu_personas_code')        |      12.4 |              14.2 |              13.6 |                 16.8 |
| ('formal_structured', 'tikz')           |      67.4 |              33   |              33.3 |                 33.3 |
| ('formal_structured', 'lean')           |      17.4 |              36.2 |              33.3 |                 33.3 |
| ('formal_structured', 'sql')            |      15.2 |              30.8 |              33.3 |                 33.3 |
| ('general_chat', 'information_seeking') |      43.1 |              43.1 |              43   |                 34.2 |
| ('general_chat', 'advice_seeking')      |      16.2 |              16.1 |              16.2 |                 17.9 |
| ('general_chat', 'tulu_persona_if')     |      13.2 |              13.2 |              13.2 |                 14.6 |
| ('general_chat', 'reasoning')           |      10.7 |              10.7 |              10.6 |                 12.7 |
| ('general_chat', 'planning')            |       5.4 |               5.4 |               5.4 |                  6.6 |
| ('general_chat', 'data_analysis')       |       4.6 |               4.6 |               4.6 |                  5.6 |
| ('general_chat', 'editing')             |       2.4 |               2.5 |               2.5 |                  3   |
| ('general_chat', 'brainstorming')       |       2.4 |               2.4 |               2.4 |                  2.9 |
| ('general_chat', 'creative_writing')    |       2.1 |               2.1 |               2.1 |                  2.5 |
| ('math', 'algebra')                     |      56.8 |              54.2 |              54.6 |                 38.3 |
| ('math', 'geometry')                    |      15.8 |              16.7 |              16.2 |                 18.1 |
| ('math', 'number_theory')               |       9.4 |              10.7 |              10.1 |                 14   |
| ('math', 'combinatorics')               |       7.7 |               8.7 |               8.2 |                 11.5 |
| ('math', 'logic_and_puzzles')           |       3.8 |               3.9 |               4.4 |                  7.1 |
| ('math', 'calculus')                    |       2.8 |               2.1 |               2.8 |                  3.9 |
| ('math', 'inequalities')                |       2.3 |               2.4 |               2.3 |                  4.4 |
| ('math', 'other')                       |       1.2 |               1.3 |               1.4 |                  2.7 |
| ('persona_roleplay', 'opencharacter')   |     100   |             100   |             100   |                100   |
| ('science', 'medicine')                 |      28.2 |              32.7 |              25   |                 30.9 |
| ('science', 'math')                     |      21.6 |              17.7 |               5   |                 18.8 |
| ('science', 'biology')                  |      18.5 |              23.3 |              25   |                 22.2 |
| ('science', 'physics')                  |      14.4 |               9.9 |              19.9 |                 10.6 |
| ('science', 'chemistry')                |      10.5 |               9.5 |              15.2 |                 10   |
| ('science', 'cs')                       |       6.2 |               6.6 |               9.3 |                  7.1 |
| ('science', 'economics')                |       0.4 |               0.4 |               0.6 |                  0.4 |

## 4. Topic coverage (k-means clusters on Qwen3-Embedding-0.6B, per sub-domain)

`touched` = share of the sub-domain's clusters with at least one row; `top10` = share of rows in the 10 largest clusters (lower = more even); `eff` = effective number of clusters, exp(entropy) / k (1.0 = perfectly even).

1M mixes:

| key                              |   ('v1 1M (default)', 'touched') |   ('v1 1M (default)', 'top10') |   ('v1 1M (default)', 'eff') |   ('v2 1M (refined_1m)', 'touched') |   ('v2 1M (refined_1m)', 'top10') |   ('v2 1M (refined_1m)', 'eff') |
|:---------------------------------|---------------------------------:|-------------------------------:|-----------------------------:|------------------------------------:|----------------------------------:|--------------------------------:|
| coding/kodcode                   |                            100   |                            5.9 |                         90   |                                 100 |                               3.1 |                            97.2 |
| coding/magicoder                 |                            100   |                            7.5 |                         93   |                                 100 |                               4.2 |                            98.3 |
| coding/tulu_personas_code        |                            100   |                           11.7 |                         89.4 |                                 100 |                               8.7 |                            91.6 |
| formal_structured/lean           |                            100   |                            7.4 |                         89.9 |                                 100 |                               7.5 |                            90   |
| formal_structured/sql            |                            100   |                            7.6 |                         92.8 |                                 100 |                               4   |                            97.9 |
| formal_structured/tikz           |                            100   |                            4.4 |                         87.8 |                                 100 |                               1.8 |                            99   |
| general_chat/advice_seeking      |                            100   |                            9.3 |                         95.5 |                                 100 |                               6.5 |                            97.8 |
| general_chat/brainstorming       |                            100   |                           25.8 |                         88.9 |                                 100 |                              26   |                            88.7 |
| general_chat/creative_writing    |                            100   |                           25.1 |                         90.6 |                                 100 |                              25   |                            90.6 |
| general_chat/data_analysis       |                            100   |                           16.9 |                         92.3 |                                 100 |                              16.2 |                            92.6 |
| general_chat/editing             |                            100   |                           28.6 |                         87   |                                 100 |                              28.4 |                            87.2 |
| general_chat/information_seeking |                            100   |                            6.7 |                         95.6 |                                 100 |                               3.4 |                            99.9 |
| general_chat/planning            |                            100   |                           16   |                         92.7 |                                 100 |                              15.9 |                            93   |
| general_chat/reasoning           |                            100   |                           11.1 |                         95.6 |                                 100 |                               9.2 |                            96.5 |
| general_chat/tulu_persona_if     |                            100   |                           12.9 |                         91.9 |                                 100 |                               8   |                            95.6 |
| math/algebra                     |                            100   |                            5.1 |                         89.7 |                                 100 |                               2.1 |                            99.3 |
| math/calculus                    |                            100   |                           17.9 |                         88.8 |                                 100 |                              17.9 |                            86.9 |
| math/combinatorics               |                            100   |                           12.3 |                         85.3 |                                 100 |                               6.9 |                            93.1 |
| math/geometry                    |                            100   |                            8.4 |                         89.2 |                                 100 |                               4.4 |                            96.6 |
| math/inequalities                |                            100   |                           19.8 |                         86.3 |                                 100 |                              16.6 |                            89.6 |
| math/logic_and_puzzles           |                            100   |                           15.6 |                         83.9 |                                 100 |                              11.2 |                            88.7 |
| math/number_theory               |                            100   |                           11.1 |                         87.4 |                                 100 |                               5.7 |                            96.3 |
| math/other                       |                            100   |                           27.3 |                         84.8 |                                 100 |                              23   |                            89.5 |
| persona_roleplay/opencharacter   |                            100   |                            5.3 |                         93.4 |                                 100 |                               4.4 |                            93.6 |
| science/biology                  |                            100   |                            9.4 |                         90.8 |                                 100 |                               6.9 |                            94.5 |
| science/chemistry                |                            100   |                           11.2 |                         92.9 |                                 100 |                              11.8 |                            89.8 |
| science/cs                       |                            100   |                           15.5 |                         90.5 |                                 100 |                              16.3 |                            88.7 |
| science/economics                |                            100   |                           49.3 |                         83.9 |                                 100 |                              50.3 |                            82.5 |
| science/math                     |                             99.6 |                           12.9 |                         78.6 |                                 100 |                              11.3 |                            83.2 |
| science/medicine                 |                            100   |                            7.9 |                         91.6 |                                 100 |                               6.6 |                            94.8 |
| science/physics                  |                            100   |                           10.4 |                         92.8 |                                 100 |                              12.6 |                            87.6 |

Pools:

| key                              |   ('v1 pool', 'touched') |   ('v1 pool', 'top10') |   ('v1 pool', 'eff') |   ('v2 refined pool', 'touched') |   ('v2 refined pool', 'top10') |   ('v2 refined pool', 'eff') |
|:---------------------------------|-------------------------:|-----------------------:|---------------------:|---------------------------------:|-------------------------------:|-----------------------------:|
| coding/kodcode                   |                      100 |                    5.9 |                 90.1 |                              100 |                            5.7 |                         88.9 |
| coding/magicoder                 |                      100 |                    7.5 |                 93.1 |                              100 |                            7.5 |                         93   |
| coding/tulu_personas_code        |                      100 |                   11.8 |                 89.4 |                              100 |                           11.5 |                         89.6 |
| formal_structured/lean           |                      100 |                    6.8 |                 89.8 |                              100 |                            6.8 |                         90.2 |
| formal_structured/sql            |                      100 |                    7.8 |                 92.8 |                              100 |                            7.9 |                         92.3 |
| formal_structured/tikz           |                      100 |                    4   |                 88.6 |                              100 |                            2.3 |                         97.9 |
| general_chat/advice_seeking      |                      100 |                    9.2 |                 95.6 |                              100 |                            9.3 |                         95.6 |
| general_chat/brainstorming       |                      100 |                   26   |                 88.6 |                              100 |                           26   |                         88.6 |
| general_chat/creative_writing    |                      100 |                   25   |                 90.6 |                              100 |                           25   |                         90.6 |
| general_chat/data_analysis       |                      100 |                   16.6 |                 92.5 |                              100 |                           16.2 |                         92.6 |
| general_chat/editing             |                      100 |                   28.4 |                 87.3 |                              100 |                           28.4 |                         87.3 |
| general_chat/information_seeking |                      100 |                    6.8 |                 95.5 |                              100 |                            6.8 |                         95.5 |
| general_chat/planning            |                      100 |                   16.2 |                 92.8 |                              100 |                           16.1 |                         92.9 |
| general_chat/reasoning           |                      100 |                   11   |                 95.8 |                              100 |                           11   |                         95.8 |
| general_chat/tulu_persona_if     |                      100 |                   12.9 |                 91.9 |                              100 |                           12.9 |                         91.9 |
| math/algebra                     |                      100 |                    5.4 |                 90.3 |                              100 |                            4.9 |                         89.7 |
| math/calculus                    |                      100 |                   17.5 |                 88.9 |                              100 |                           18.8 |                         86   |
| math/combinatorics               |                      100 |                   12.2 |                 86.4 |                              100 |                           12.5 |                         84.8 |
| math/geometry                    |                      100 |                    8.9 |                 89.7 |                              100 |                            9.8 |                         87.1 |
| math/inequalities                |                      100 |                   19.3 |                 88   |                              100 |                           17.8 |                         88.5 |
| math/logic_and_puzzles           |                      100 |                   15.4 |                 85.9 |                              100 |                           15.8 |                         84   |
| math/number_theory               |                      100 |                   10.3 |                 89.7 |                              100 |                           11   |                         88.2 |
| math/other                       |                      100 |                   27.5 |                 85.2 |                              100 |                           23.6 |                         89.4 |
| persona_roleplay/opencharacter   |                      100 |                    5.3 |                 93.4 |                              100 |                            4.4 |                         93.6 |
| science/biology                  |                      100 |                    9   |                 92.2 |                              100 |                            9.6 |                         90.8 |
| science/chemistry                |                      100 |                   11.7 |                 92.4 |                              100 |                           12.3 |                         89.5 |
| science/cs                       |                      100 |                   15.5 |                 90.2 |                              100 |                           16.5 |                         88.4 |
| science/economics                |                      100 |                   49.3 |                 83.4 |                              100 |                           50.3 |                         82.4 |
| science/math                     |                      100 |                    9.1 |                 92.4 |                              100 |                           11.5 |                         82.7 |
| science/medicine                 |                      100 |                    7.2 |                 93.8 |                              100 |                            8.3 |                         91.3 |
| science/physics                  |                      100 |                   10.6 |                 92.6 |                              100 |                           12.9 |                         87.4 |

## 5. Properties (share of rows, %)

**prompt length (tokens)**

| len_band   |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-----------|----------:|------------------:|------------------:|---------------------:|
| 1024-2047  |       3.2 |               4   |               4.1 |                  4.2 |
| 128-255    |      23.7 |              18.9 |              18.5 |                 18   |
| 2048+      |       0.7 |               0.9 |               0.9 |                  1   |
| 256-511    |      26   |              25.8 |              29.5 |                 30   |
| 32-63      |      19.2 |              20.7 |              19.3 |                 19.1 |
| 512-1023   |       2.3 |               2.8 |               2.3 |                  2.7 |
| 64-127     |      18   |              18.4 |              16.2 |                 16.4 |
| <32        |       6.9 |               8.4 |               9.1 |                  8.7 |

**phrasing**

| phrasing           |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-------------------|----------:|------------------:|------------------:|---------------------:|
| statement          |      47.6 |              40.4 |              38.2 |                 38.2 |
| question           |      29.3 |              32.2 |              35.1 |                 33.4 |
| instruction        |      17.5 |              20.2 |              19.3 |                 20.2 |
| statement+question |       5.7 |               7.2 |               7.5 |                  8.1 |

**format markers**

|           |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:----------|----------:|------------------:|------------------:|---------------------:|
| has_latex |      30.2 |              24.4 |              18.4 |                 19.3 |
| has_code  |      13.8 |              16.6 |              15.8 |                 16.6 |
| has_list  |       9.5 |              12.3 |              11.6 |                 12.8 |
| has_table |       0.2 |               0.2 |               0.2 |                  0.2 |

## 6. Source labels inside domains (share of the sub-domain / domain, %)

**NuminaMath source**

| m_source       |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:---------------|----------:|------------------:|------------------:|---------------------:|
| amc_aime       |       0.2 |               0.2 |               0.2 |                  0.3 |
| aops_forum     |       2.6 |               3.5 |               3.4 |                  5.7 |
| cn_contest     |       2   |               2.4 |               2.4 |                  3.8 |
| cn_k12         |      27.5 |              30   |              25   |                 22.1 |
| inequalities   |       0.2 |               0.2 |               0.2 |                  0.3 |
| metamath       |       1.7 |               1.6 |               1.6 |                  1.8 |
| number_theory  |       0.1 |               0.1 |               0.1 |                  0.2 |
| olympiads      |      14.3 |              17.6 |              17.7 |                 28.5 |
| olympiads_ref  |       0.1 |               0.2 |               0.1 |                  0.2 |
| orca_math      |      26.9 |              19.8 |              25   |                 14.1 |
| synthetic_math |      24.4 |              24.5 |              24.3 |                 23   |

**KodCode subset**

| m_subset       |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:---------------|----------:|------------------:|------------------:|---------------------:|
| Algorithm      |      12.4 |              14.1 |              12.2 |                 15.9 |
| Apps           |       6.2 |               5.8 |               6.2 |                  6.2 |
| Code_Contests  |      11.1 |              11.5 |              11.3 |                 10.4 |
| Codeforces     |      10.3 |              10.4 |              10.4 |                 10.3 |
| Data_Structure |       9.9 |               5.5 |               9.8 |                  6.5 |
| Docs           |      12.3 |              14.9 |              12.2 |                 14.1 |
| Leetcode       |      10.2 |               9.4 |              10.2 |                 10.1 |
| Package        |       3.9 |               4.9 |               3.9 |                  5.5 |
| Taco           |      23.7 |              23.6 |              23.7 |                 21   |

**KodCode difficulty**

| m_gpt_difficulty   |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-------------------|----------:|------------------:|------------------:|---------------------:|
| easy               |      49.7 |              47.5 |              49.3 |                 39.5 |
| medium             |      26.8 |              27.2 |              27.1 |                 31.8 |
| hard               |      23.5 |              25.3 |              23.5 |                 28.7 |

**Magicoder language**

| m_lang     |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-----------|----------:|------------------:|------------------:|---------------------:|
| cpp        |       6.3 |               6.3 |               6.3 |                  6.5 |
| csharp     |       5.9 |               5.9 |               5.9 |                  5.8 |
| java       |       6   |               6   |               6   |                  6.1 |
| php        |       6   |               6   |               6   |                  6.2 |
| python     |      50.9 |              50.9 |              50.9 |                 51.1 |
| rust       |       6.3 |               6.3 |               6.3 |                  5.8 |
| shell      |       6.3 |               6.3 |               6.3 |                  6.6 |
| swift      |       6   |               5.9 |               5.9 |                  5.9 |
| typescript |       6.3 |               6.3 |               6.3 |                  6.1 |

**Magpie difficulty**

| m_difficulty   |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:---------------|----------:|------------------:|------------------:|---------------------:|
| medium         |      57.2 |              57.4 |              57.3 |                 68.5 |
| easy           |      40.3 |              40   |              40.1 |                 28.9 |
| hard           |       2   |               2   |               2   |                  2.4 |
| very easy      |       0.6 |               0.6 |               0.5 |                  0.1 |
| very hard      |       0   |               0   |               0   |                  0   |

**SQL complexity**

| m_sql_complexity   |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-------------------|----------:|------------------:|------------------:|---------------------:|
| Complex            |      34.2 |              34.2 |                34 |                 42   |
| Highly Complex     |      24.9 |              24.8 |                25 |                 31.2 |
| Moderate           |      30.9 |              30.9 |                31 |                 23.1 |
| Simple             |      10   |              10.1 |                10 |                  3.6 |

**TikZ source**

| m_source   |   v1 pool |   v2 refined pool |   v1 1M (default) |   v2 1M (refined_1m) |
|:-----------|----------:|------------------:|------------------:|---------------------:|
| arxiv      |      70.9 |              55.3 |              45   |                 67.6 |
| tex        |      19   |              29.3 |              36.3 |                 20.9 |
| github     |      10.1 |              15.4 |              18.7 |                 11.5 |

KodCode rows solved by every model (pass 100 %): v1 pool 23.8% → v2 refined 21.2%.

Role-play in v2 refined pool: 93,325 distinct questions, 19,872 characters, 1.78 rows per question (v1 pool 1.92).

## 7. OOD overlap removed

509 pool rows flagged and excluded (by OOD set: {'HumanEval': 216, 'gsm8k_test': 15, 'kodcode_label': 296, 'qa': 2, 'question': 41, 'tool_call': 7}). Sets: RedHatAI/speculator_benchmarks @ 2ae86aff (8 files) + GSM8K test.
