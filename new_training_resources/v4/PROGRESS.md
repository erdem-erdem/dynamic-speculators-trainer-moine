# v4 — formal / structured rebuilt (task types, no near-copies, SQL long/short)

Status: **built 2026-11-20.** 1,231,092 rows (`data/final/v4_refined_pool/`: 1,195,092 train / 18,000 validation /
18,000 test). Formal 139,702 = SQL 45,680 · Lean 46,056 · TikZ 47,966. Other domains = v3, unchanged.
Released privately as `erdem-erdem/dyn-spec-train-1.4M-decontaminated` (replaces the v3 contents of that repo).

Recipe: `config_v4.yaml`, templates `formal_templates.yaml`, builder `scripts/v4/formal_v4.py` (reuses the v3
p5 steps for candidates, order, near-copy detection and holdout). Stats: `data/processed/v4/formal_stats.json`;
checks `check_v4.md`.

## Request (2026-11-20)
- Formal was 243K rows (18 % of rows, 46 % of prompt tokens; SQL 5.6 % of rows, 33.9 % of prompt tokens).
- No near-copies in formal (other domains untouched); minimal repetition; variety in what the target model writes.
- Ideas accepted: task-type variety from existing source content (idea 2) and label-based balancing (idea 3).
- SQL: half long context (full schema), half short. Formal sub-domain targets 45–50K. Total ≈ 1.2M is fine.
- Keep a document that explains the whole curation process up to the latest version (for the paper):
  `../CURATION_PROCESS.md`, generated from `release/README.md` + `docs/curation_appendix.md`.

## What was done
| Step | Result |
|---|---|
| v3 formal candidates (OOD, PB, copy dedup, opener cap) | 509,901 |
| near-copies removed (cos ≥ 0.93; Lean 0.97) | Lean −32,373 · TikZ −37,231 · SQL −307 → 439,990 |
| SQL: duplicate query in a database; ≤ 3 per database (style round-robin) | 82,478 → 49,680 |
| Lean: duplicate informal problem | 55,900 → 55,086 |
| TikZ: code needing external files | 301,612 → 299,700 |
| holdout 1K + 1K per sub-domain; same-database / near-copy neighbours removed | SQL −4,000, Lean −9 |
| selection with category caps (SQL feature ≤ 30 %; Lean inequality ≤ 35 → 45 %, others ≤ 30 → 35 %; TikZ figure type ≤ 25 → 35 %, arXiv ≤ 55 %) | SQL 45,680 · Lean 46,056 · TikZ 47,966 |
| task types (deficit assignment, per split) | SQL write 40 / explain 15 / fix 15 / rewrite 15 / question 15; Lean prove 40 / formalize 25 / informal proof 20 / explain 15; TikZ draw 40 / modify 25 / refactor 20 / explain 15 |
| SQL schema variant | half `full` (median 1,609 tokens), half `relevant_tables` (+1 distractor; 837) |
| templates | intro × lead × 4 instructions (different answer shapes) × ask-first/last |
| re-checks | 0 benchmark 13-gram hits, 0 open-perfectblend exact matches, 0 duplicate prompts |

Result: formal 31.1 % of prompt tokens (SQL 20.6 %; 25.4 % if all schemas were full). Topic evenness: TikZ 98 %,
SQL 96 %, Lean 92 %. Lean inequality share 53 % → 36 %.

Deviation from the brainstorm: SQL kept ≤ 3 (not 1–2) questions per database, since 16.5K databases × 2 cannot
reach 45K; the 3 rows of a database get different task types (only `write_query` may repeat).

## Notes / open
- `fix_query` bugs are single rule-based edits; derived tasks were not executed / compiled.
- The `refined_1m` equal-domain mix was not rebuilt for v4 (formal has 140K < 166K per domain).
