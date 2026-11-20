# NEWMIX TODO (living; see PLAN.md for the steps)

- [x] Delete `activation-store-mix100k` (records kept in `output/dflash-lora/deleted-store-records/`)
- [x] Decoding check → **sampling** (greedy loops 2.2 %; `DECODING_CHECK.md`)
- [x] Code: configurable `categories` (regression: only the 5 known `modal` failures after the fallback fix)
- [ ] Release builder: `build_release.py` written; selection done (n0001-102k); responses + package pending
- [ ] Recipes written (`examples/dflash-lora/newmix/`); eval_splits.json after packaging; trajectory SHA after push
- [ ] Fill 24K and 100K stores (+ OOD v3, online ≡ offline check)
- [ ] Push trajectories and both stores to HF; record SHAs in PROGRESS and RUNLOG
- [ ] Update `dflash_port/PROGRESS.md`, `RUNLOG.md`, `EXPERIMENT_MATRIX.md` pointers
- [ ] Commit locally
- [ ] STOP: wait for the user's training go (24K: base vs static LoRA vs shared-head generator < 500M, equal rank)
- [ ] Later (after go): `compare_arms.py` / `summarize_runs.py` still hard-code the 4 Nemotron categories
