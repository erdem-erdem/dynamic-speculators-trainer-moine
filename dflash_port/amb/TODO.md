# AMB TODO (living; see PLAN.md)

## Build (autonomous, 2026-11-21)
- [x] Config field `architecture.parameterization` (factors | core), validation
- [x] Model: core A/B masters (fp32), per-type M heads, decode path, helper methods
- [x] GENDIAG diagnostics + reading controls support core generators
- [x] Unit tests (identity, rank, gradients, batching, dtype, state dict, legacy identity)
- [x] Full generator unit-test suite passes (known modal failures excepted)
- [x] Recipes + matrices for NEWMIX 24K / 102K (3 epochs)
- [x] GPU smoke: short training + eval + reload + controls; memory / speed per update
- [x] Docs: PROGRESS, EXPERIMENT_MATRIX, RUNLOG; commit

## Optional
- [ ] GENDIAG offline summary scripts (internals.py, summarize_diag.py) for M heads

## Trainings (user go 2026-11-21: AMB r64 + full fine-tune, 24K and 102K)
- [x] Full fine-tune arm implemented + tested; LR probe → 3e-5
- [x] AMB 24K: train (4,000 upd) + eval + test done 11:0x; OOD v4 running; HF push after lane
- [x] AMB 24K: OOD done; HF push verified (hub.json)
- [x] AMB 24K reading controls (queued; runs after full FT 24K frees GPU 1)
- [x] Full FT 24K (GPU 1) → eval / test / OOD done 12:36; HF push started
- [x] AMB 102K (GPU 1, since 08:14, ETA ≈ 20:00) → eval / test / OOD → HF → controls
- [x] Full FT 102K (GPU 0, queued after AMB 24K lane) → eval / test / OOD → HF
- [x] Comparison export (`amb/export_compare.py`) + page template built
- [x] `analysis.py --resamples 5000`; export; final page publish
- [x] Report `reporting/dflash/AMB.md` (AMB + full FT; 5-way comparison at 24K and 102K)
- [x] Final academic artifact (https://claude.ai/artifact/JVxwajH7b73psoDGtBf4pJ): base vs static LoRA vs big generator vs AMB (M generator) vs full FT, 24K + 102K,
      with method/workflow diagrams
- [x] EXPERIMENT_MATRIX, RUNLOG, dflash_port/PROGRESS pointers; commit

## Future directions (user 2026-11-21)
- Diagonal M = diag(1 + s(x)) (needs SVD-aligned A,B to be meaningful)
- Low-rank M = I + U(x)V(x)ᵀ, k = 4

## Next (open, for the user to decide)
- Generator (AMB or big) on top of the full-FT drafter
- High-rank static on NEWMIX 102K; serving benchmark of the best arms
