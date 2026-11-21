# AMB: core-matrix generator ΔW = B · M(x) · A (plan)

> Started 2026-11-21. Working record for the A·M·B generator. Living files: `PROGRESS.md` (what happened, with
> evidence), `TODO.md` (open items). Report (after runs): `reporting/dflash/AMB.md`.

## User decisions (2026-11-21)

- Format **W = B · M(x) · A**: A, B and the generator (which emits M) are all trained; at inference A and B are fixed,
  **only M is dynamic** (one r × r matrix per module per prompt). Allows small heads.
- **Rank r = 64** (matched to the NEWMIX static r64 and generator r64 runs).
- **Head sharing: per type** (one M head per module type q / k / v / o, layers told apart by the layer embedding; as the
  current shared-head generator).
- **M form: full, M = I + g(x)**, head zero-initialised so training starts as a plain static LoRA.
- The other two forms (diagonal M, low-rank M with k = 4) are **future directions**, recorded in
  `reporting/dflash/experiment_suggestions/plan_new_directions_2026-11-18.md` §4 and `future_core_matrix_generator.md`.
- After implementation and tests: train the AMB generator on NEWMIX 24K and 102K, 3 epochs each — **only after the
  user confirms**. This phase prepares the codebase so those runs can start immediately.
- Same procedure as before: PLAN / PROGRESS / TODO, results documented, W&B, HF push, regular local commits.

## Method

For every adapted module k (q/k/v/o of the 5 drafter layers = 20 modules):

    ΔW_k(x) = (α / r) · B_k · M_k(x) · A_k,      M_k(x) = I_r + g_k(x),      g_k(x) = H_type(k) · d_k(x) + c_type(k)

- A_k (r × in) and B_k (out × r): trained parameters, shared by all prompts (a static LoRA). Init as the static LoRA:
  A Kaiming-uniform, B = 0.
- d_k(x): the existing generator trunk (encoder → pooled condition z → decoder with module / layer embeddings), unchanged.
- H_type, c_type: one linear head per module type, decoder_width → r² (64 × 64 = 4,096), weight and bias zero-initialised,
  so g = 0 and M = I at the start: the model is exactly a static LoRA B·A at update 0.
- Implementation returns the pair (A_k, B_k · M_k(x)) per row, so the drafter path (`AdapterLinear`, functional_call),
  cohort batching, detached-leaf gradient routing, offline evaluation and checkpoints are unchanged.
- Gradients: ∂L/∂g = (α/r) Bᵀ (∂L/∂ΔW) Aᵀ is zero while B = 0, so the dynamic part starts after B has moved (a few
  updates). The trunk gets no gradient while H = 0 (as in the current generator, whose head weights also start at 0).
- Precision: A and B are kept as float32 master weights (like the static LoRA's parameters) even when the generator runs
  in bfloat16; the trunk and heads follow `generator_dtype`.

Parameter count at the NEWMIX settings (decoder 256, condition 32, r 64): A,B 8,519,680 (= static r64); M heads
4 × (256 + 1) × 4,096 = 4,210,688; trunk ≈ 10.6M (encoder input 20,481 → 512 dominates). Total ≈ 23M, vs 448.8M for the
current generator r64.

## Expectation (from the NEWMIX reading controls)

The current generator's lead over static r64 decomposed into ≈ 0.03 "better single update" (the average of its generated
updates has rank > 64), domain routing (≈ 0.03 at 24K, ≈ 0.08 at 102K) and a per-prompt part (≈ 0 / ≈ 0.02). AMB keeps
every ΔW(x) inside one rank-64 subspace, so the first part cannot appear: AMB r64 − static r64 should be at most the
routing + per-prompt part. That is what the runs measure.

## Steps

1. Config: `Architecture.parameterization: "factors" | "core"` (default omitted from the dump, so earlier run identities
   are unchanged). Validation: core requires head_sharing per_module / per_type, no head centring.
2. Model: core parameters and heads in `LoRAGenerator`; `decode_factors` core path; helper methods used by analysis code
   (`head_factors(name, decoded)`, `prompt_free_factors()`), fp32 master A/B.
3. Analysis code: GENDIAG diagnostics (group patterns, head static/dynamic split for M), reading controls
   (`special_factors`, `mean_decoder_factors`) through the helpers; serving bundle unaffected (block drafters refused).
4. Tests (unit): identity at init (= static LoRA B·A, B = 0 ⇒ ΔW = 0); g = 0 with non-zero A,B equals B·A exactly;
   ΔW rank ≤ r; gradients reach A, B, heads and (after heads are non-zero) the trunk; cohort batching = serial;
   fp32 masters survive `.to(bfloat16)`; state_dict round trip; factors-mode identity unchanged; diagnostics groups.
5. Recipes and matrices: `examples/dflash-lora/newmix/amb_r64_{24k,100k}.yaml`, matrices
   `newmix{24k,100k}_amb_r64.yaml` (train, eval, test, OOD v4), W&B names, HF repo ids.
6. Smoke (GPU): a short real training on the 24K store (≈ 40 updates, tiny validation) with eval; memory and speed per
   update; checkpoint reload and offline eval through `run_arm.py --mode eval`; reading controls on the smoke checkpoint.
7. Documentation: PROGRESS / TODO, EXPERIMENT_MATRIX row, RUNLOG pointer, commit.

Out of scope until the user confirms: the 24K / 102K trainings.
