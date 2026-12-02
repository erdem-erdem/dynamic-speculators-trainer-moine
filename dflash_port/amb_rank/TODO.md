# AMB rank sweep — TODO

- [x] Recipes, training recipes, matrices (r 4–1024, α/r = 2); dry runs; diffs vs r64.
- [x] Smokes (round 1: Triton cache + probe OOM at r512/r1024; round 2: all 8 pass).
- [x] Instrumentation: core probe from r×r Grams; GENDIAG_TRAJECTORY windows; snapshots at every validation point.
- [x] Shared-A host factors + Gram (eval similarity / controls / posthoc at r512–r1024); tested on the r1024 smoke
      (eval reproduces 0.44830 vs 0.44829; controls 600 rows 16 min; posthoc r128 7.5 min).
- [x] Lanes launched 2026-12-01 12:19 UTC (`scripts/dflash_port/amb_rank/launch.sh`).
- [x] Analysis queue started (waits per lane): controls + posthoc per rank, posthoc for AMB r64 reference.
- [x] Monitor lanes (log `/workspace/yusuf/runs/amb_rank/lanes/lane_r<r>.log`; host anon in `.../smoke/memwatch.log`).
- [x] After all lanes: `compare_arms.py` (validation, test, OOD v4) vs AMB r64 and static r64, 10,000 resamples.
- [x] If best validation ≠ final for a rank: evaluate test/OOD at the best-validation snapshot (GENDIAG snapshot →
      checkpoint) and report both.
- [x] GENDIAG summary per rank: probe dW geometry over training (ρ-type spread, η²), trajectory windows
      (loss-change allocation by group, reading/writing relative-step ratio per window), zgrad shared share.
- [x] HF: push_matrix runs in background per lane (private); add GENDIAG diag.jsonl (not snapshots) to each repo.
- [x] Report `reporting/dflash/AMB_RANK.md`; plot quality vs rank (log2 x) with r64 and static r64 marked; page.

## Done 2026-12-02 03:40 UTC

All 8 ranks trained, evaluated, analysed and on HF (private, with `analysis/`). Report `reporting/dflash/AMB_RANK.md`,
page https://claude.ai/artifact/E1JJncCzaN1juggdxmj81r. Open follow-ups are in the report's *Next (open)*.
