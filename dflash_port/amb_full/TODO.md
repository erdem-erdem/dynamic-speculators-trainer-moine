# AMB full-data online run — TODO

- [x] Online ≡ offline check (60-update smokes, extraction compare) — PROGRESS 2026-11-28
- [x] Full selection `n0002-full` (1,195,092 train + 5,100 held-out; n0001 rows identical; disjointness)
- [x] Seed 107,100 n0001 responses
- [x] Package + loader test release `n0002-pkgtest` (byte-identical to n0001 subsets; partial / held-out-free subset)
- [x] Launcher smoke (`SMOKE=1 run.sh`): W&B, private HF snapshots + final publish, GENDIAG, extractor kill →
      automatic restart, test eval
- [x] Trainer kill -9 → rerun resumes from the last checkpoint and the same W&B run
- [x] Online client speed-up (mmap + clone; 7x less CPU per extraction)
- [x] Full run started (`run.sh`, 2026-11-28 12:34): responses phase
- [ ] Responses done (≈ 14 h) → package → recipes → extractor → summaries → training starts (automatic)
- [ ] Check the run once training has started: summaries time, data wait / s per update, W&B, first validation
      (update 0 ≈ 0.4447 = base), GENDIAG, first hub_sync snapshot (update 5,000)
- [ ] After the run (automatic): eval / test / OOD v4, private publish, controls + posthoc_dynamics
- [ ] Report `reporting/dflash/AMB_FULL.md` vs static r64 / big generator / AMB 24K / 102K
- [ ] Optional cleanup of own test files: `datasets/.../releases/n0002-pkgtest`, `release-work/n0002-pkgtest`,
      smoke repos `erdem-erdem/dyn-spec-dflash-smoke-amb-full-{launcher,resume}` (private) — ask before deleting repos
