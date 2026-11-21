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

## After the user confirms
- [ ] Train AMB r64 on 24K (3 ep) → eval / test / OOD v4 → controls → HF push (HF public quota is full!)
- [ ] Train AMB r64 on 102K (3 ep) → same
- [ ] Report `reporting/dflash/AMB.md`; add to the results page

## Future directions (user 2026-11-21)
- Diagonal M = diag(1 + s(x)) (needs SVD-aligned A,B to be meaningful)
- Low-rank M = I + U(x)V(x)ᵀ, k = 4
