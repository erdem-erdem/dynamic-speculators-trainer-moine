# NEWMIX TODO (living; see PLAN.md for the steps)

## Phase 1 — stores
- [x] Delete `activation-store-mix100k` (records kept in `output/dflash-lora/deleted-store-records/`)
- [x] Decoding check → **sampling** (greedy loops 2.2 %; `DECODING_CHECK.md`)
- [x] Code: configurable `categories`
- [x] Evaluation sets decided (`EVALUATION.md`)
- [x] Release `n0001-102k` built / pushed (@ a19cde43); OOD v4 pushed (@ a2d39632); recipes + eval split files
- [x] 24K store filled (+ OOD v4); online ≡ offline difference explained (batch-dependent bf16; store consistent)
- [ ] 24K store push — BLOCKED: HF private storage limit (user decision: public / upgrade / no store upload)
- [ ] 100K store fill (running) → check → push → record SHA
- [ ] RUNLOG / `dflash_port/PROGRESS.md` / EXPERIMENT_MATRIX pointers

## Phase 2 — evaluation readiness and training prep (PLAN "Phase 2")
- [x] `compare_arms.py` / `summarize_runs.py`: any category set
- [x] `run_arm.py --eval-rows` (main vs extended eval rows); `--checkpoint-from` (cross-eval, guarded)
- [x] 24K training recipes (static r64, generator r64 shared heads) + matrices; dry-resolved
- [x] Base evals (main + extended val/test, OOD v4): base τ test 5.859, OOD v4 6.161
- [ ] Old Nemotron checkpoints on new test + OOD v4 — recipes + runner ready (dry OK); running (GPU 0)
- [ ] STOP: wait for the user's training go
