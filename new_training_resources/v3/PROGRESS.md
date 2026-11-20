# v3 — v2 refined pool without mlabonne/open-perfectblend copies

Status: **built 2026-11-20.** Refined pool **1,334,080 rows** (`data/final/v3_refined_pool/`: 1,298,080 train /
18,000 validation / 18,000 test) and `data/final/v3_refined_1m/` (999,334). v2 files are untouched.

Recipe: `config_v3.yaml` (merged over `../v2/config_v2.yaml`). Build:
```
./run.sh scripts/v2/p5_refine.py --profile v3          # -> data/processed/v3/{refined_pool,holdout.parquet,p5_stats.json}
./run.sh scripts/v3/check_v3.py > v3/check_v3.md        # overlap categories v2 vs v3, sources, splits
./run.sh scripts/s4_assemble.py --profile v3 --mix refined_1m --full --skip-leak-check --no-jsonl --name v3_refined_pool
./run.sh scripts/s4_assemble.py --profile v3 --mix refined_1m --skip-leak-check --no-jsonl --name v3_refined_1m
```

## Request (2026-11-20)
After the PerfectBlend audit (`../audit/perfectblend/REPORT.md`): remove rows that are **exact**, **exact with
punctuation ignored**, or **near-identical** (cosine ≥ 0.95 and word-3-gram Jaccard ≥ 0.5) to a PerfectBlend prompt,
in every domain. Math: drop the near-100 %-copy sources (NuminaMath `orca_math` = Orca-Math-200k, `metamath` =
MetaMathQA); synthetic rewrites ("very similar") are fine. Math must stay **≥ 300K**, at a natural (non-round)
count; loosen our own filters if needed.

## What changed vs v2 (all in `config_v3.yaml`)
| step | change | effect |
|---|---|---|
| 1b external exclusion (new) | drop math `m_source ∈ {orca_math, metamath}` | −133,888 / −8,397 v1-pool math rows |
| 1b external exclusion (new) | drop PerfectBlend copies (exact, loose exact, near-identical) in all domains | math −3,378; role-play / general / science / coding a few each |
| 2 copy rule, math only | a copy must also have the **same numbers** (`copy_same_numbers: [math]`) | 54.5K → 25.4K rows deleted as copies. The same problem with other numbers is a different problem (different answer); those variants stay soft-demoted, so they fill only the tail |
| targets | math `~375000` → `all` | every math row left after filters: **301,907** |
| caps | math caps without the orca_math entries | — |
| role-play | selection headroom 1.05 → 1.07 (+ loop stop guard in `persona_select`) | keeps 166,000; per-character cap rose 12 → 20 |

Without the math copy-rule change, math would be 271,181 (measured, dry run).

## Result
See `check_v3.md` for the full tables.

| PerfectBlend category | v2 | v3 |
|---|---:|---:|
| exact | 80,442 | 0 |
| exact, punctuation ignored | 526 | 0 |
| near-identical | 1,281 | 0 |
| very similar (cos ≥ 0.90) | 19,277 | 26,679 |
| related (0.85–0.90) | 42,616 | 48,216 |

| domain | v2 | v3 |
|---|---:|---:|
| general_chat | 203,466 | 203,446 |
| math | 361,942 | **301,907** |
| coding | 240,029 | 240,029 |
| science | 180,001 | 180,008 |
| persona_roleplay | 166,000 | 166,000 |
| formal_structured | 242,690 | 242,690 |
| **total** | 1,394,128 | **1,334,080** |

Math sources v2 → v3: cn_k12 108.6K → 105.9K, synthetic_math 88.6K → 105.7K, olympiads 63.5K → 66.0K, orca_math
71.7K → 0, metamath 5.8K → 0, others ≈ unchanged. Math algebra 196K → 148K, logic_and_puzzles 14.2K → 6.8K
(orca_math was mostly word problems in these two).

Holdout: redrawn by the same rule (3K/3K per domain; formal 1K/1K per sub-domain), so validation/test of the
domains whose pool changed differ from v2. The OOD-benchmark exclusion (P4) is inherited.

## Release (2026-11-20)
Pushed privately to **`erdem-erdem/dyn-spec-train-1.4M-decontaminated`** (Hub commit `69aefea7`; loads with
`load_dataset`: 1,298,080 / 18,000 / 18,000). `release/` was rebuilt from v3 (`build_release.py` REL_VERSION = "v3";
new figure `decontamination.png`, new funnel stage). The dataset card describes decontamination as step 5
(section 9.1 benchmarks, 9.2 open-perfectblend) with no version labels. The v2 repo `erdem-erdem/dyn-spec-train-1.4M`
is unchanged.

Card notes added for v3: math topic evenness drops (algebra 90 → 72 %, logic_and_puzzles 86 → 48 %) because the
topic clusters predate decontamination and orca_math's clusters are now nearly empty; math phrasing shifts (fewer
plain questions, more LaTeX: 68 % → 83 %).

## Open
- v3 "very similar" math rows (21K) are mostly synthetic_math rewrites of MetaMathQA / MATH problems — kept by request.
