# AMB TODO (living; see PLAN.md)

## Build (autonomous, 2026-11-21)
- [ ] Config field `architecture.parameterization` (factors | core), validation
- [ ] Model: core A/B masters (fp32), per-type M heads, decode path, helper methods
- [ ] GENDIAG diagnostics + reading controls support core generators
- [ ] Unit tests (identity, rank, gradients, batching, dtype, state dict, legacy identity)
- [ ] Full generator unit-test suite passes (known modal failures excepted)
- [ ] Recipes + matrices for NEWMIX 24K / 102K (3 epochs)
- [ ] GPU smoke: short training + eval + reload + controls; memory / speed per update
- [ ] Docs: PROGRESS, EXPERIMENT_MATRIX, RUNLOG; commit

## After the user confirms
- [ ] Train AMB r64 on 24K (3 ep) → eval / test / OOD v4 → controls → HF push (HF public quota is full!)
- [ ] Train AMB r64 on 102K (3 ep) → same
- [ ] Report `reporting/dflash/AMB.md`; add to the results page

## Future directions (user 2026-11-21)
- Diagonal M = diag(1 + s(x)) (needs SVD-aligned A,B to be meaningful)
- Low-rank M = I + U(x)V(x)ᵀ, k = 4
