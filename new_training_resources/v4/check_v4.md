| category | v2 | v4 |
|---|---:|---:|
| exact | 80,442 | 0 |
| exact_loose | 526 | 0 |
| near_identical | 1,281 | 0 |
| very_similar | 19,277 | 26,679 |
| related | 42,616 | 48,216 |
| distinct | 1,249,986 | 1,156,197 |
| total | 1,394,128 | 1,231,092 |

| domain | v2 | v4 |
|---|---:|---:|
| math | 361,942 | 301,907 |
| formal_structured | 242,690 | 139,702 |
| coding | 240,029 | 240,029 |
| general_chat | 203,466 | 203,446 |
| science | 180,001 | 180,008 |
| persona_roleplay | 166,000 | 166,000 |

math sources v2 -> v4
  cn_k12: 108,591 -> 105,897
  synthetic_math: 88,626 -> 105,674
  orca_math: 71,709 -> 0
  olympiads: 63,544 -> 66,010
  aops_forum: 12,593 -> 12,590
  cn_contest: 8,614 -> 9,210
  metamath: 5,791 -> 0
  inequalities: 709 -> 820
  amc_aime: 700 -> 577
  olympiads_ref: 553 -> 607
  number_theory: 512 -> 522

math sub-domains v2 -> v4
  algebra: 196,225 -> 148,430
  geometry: 60,463 -> 60,102
  number_theory: 38,590 -> 36,584
  combinatorics: 31,392 -> 30,763
  logic_and_puzzles: 14,215 -> 6,761
  inequalities: 8,778 -> 9,332
  calculus: 7,579 -> 7,894
  other: 4,700 -> 2,041

v4 splits {'train': 1195092, 'validation': 18000, 'test': 18000} 
v4 categories by domain {'coding': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 1024, 'related': 7800, 'distinct': 231205}, 'formal_structured': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 0, 'related': 2, 'distinct': 139700}, 'general_chat': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 458, 'related': 1376, 'distinct': 201612}, 'math': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 21224, 'related': 29967, 'distinct': 250716}, 'persona_roleplay': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 3754, 'related': 8160, 'distinct': 154086}, 'science': {'exact': 0, 'exact_loose': 0, 'near_identical': 0, 'very_similar': 219, 'related': 911, 'distinct': 178878}}
