# NEWMIX TODO (living; see PLAN.md for the steps)

- [x] Delete `activation-store-mix100k` (records kept in `output/dflash-lora/deleted-store-records/`)
- [x] Decoding check → **sampling** (greedy loops 2.2 %; `DECODING_CHECK.md`)
- [x] Code: configurable `categories` (regression: only the 5 known `modal` failures after the fallback fix)
- [x] Evaluation sets decided (`EVALUATION.md`): 100 + 100 stratified (+ 200 + 200 saved), OOD v4 (1,010 rows)
- [x] Release `n0001-102k` built, packaged, pushed (trajectories @ a19cde43); OOD v4 pushed (@ a2d39632)
- [x] Recipes + eval split files (`examples/dflash-lora/newmix/`), dry-resolved
- [ ] Fill 24K and 100K stores (extended eval rows + OOD v4; online ≡ offline check) — running
- [ ] Push both stores to HF (private); record SHAs in PROGRESS and RUNLOG
- [ ] Update `dflash_port/PROGRESS.md`, `RUNLOG.md`, `EXPERIMENT_MATRIX.md` pointers
- [ ] Commit locally
- [ ] STOP: wait for the user's training go (24K: base vs static LoRA vs shared-head generator < 500M, equal rank)
- [ ] Later (after go): `compare_arms.py` / `summarize_runs.py` still hard-code the 4 Nemotron categories; offline
      eval `--mode ood` must point at OOD v4
