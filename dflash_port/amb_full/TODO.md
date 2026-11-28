# AMB full-data online run — TODO

- [x] Online ≡ offline check (60-update smokes, extraction compare) — PROGRESS 2026-11-28
- [x] Full selection `n0002-full` (1,195,092 train + 5,100 held-out; n0001 rows identical; disjointness)
- [x] Seed 107,100 n0001 responses
- [x] Package + loader test release `n0002-pkgtest` (byte-identical to n0001 subsets; partial / held-out-free subset)
- [ ] Launcher smoke (`SMOKE=1 run.sh`): W&B smoke run, private HF smoke repo, GENDIAG, extractor kill → restart,
      launcher kill → rerun resume, test eval, extraction rows/s vs consumption
- [ ] Unit tests (tests/unit/generator) after the `gendiag/common.py` env override
- [ ] Start `run.sh` (full): responses ≈ 14 h → package → train 199,182 updates ≈ 5.6 days → eval/test/OOD → publish
- [ ] Check the run once training has started (first validation, extractor throughput, W&B, first HF snapshot)
- [ ] After the run: report `reporting/dflash/AMB_FULL.md` vs static r64 / big generator / AMB 24K / 102K
- [ ] Delete the test release `datasets/.../releases/n0002-pkgtest` and `release-work/n0002-pkgtest` after the
      smoke (own test files) — kept until the smoke passes
