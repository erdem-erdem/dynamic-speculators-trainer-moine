# AMB progress (living log; newest last)

## 2026-11-21

- User chose the format and settings (r 64, per-type heads, full M = I + g(x)); trainings wait for the user's go. Plan:
  `PLAN.md`. Diagonal and low-rank M recorded as future directions.
- Code survey: generated factors are consumed as (A, B) pairs everywhere (campaign_train detached leaves, offline eval,
  GENDIAG, controls). Returning (A, B·M(x)) keeps all of it unchanged; only head-specific analysis code (GENDIAG
  `capture`, controls `special_factors` / `mean_decoder_factors`, diagnostics group patterns) needs a core path.
- **Implemented** (uncommitted until tests pass):
  - `config.Architecture.parameterization` ("factors" default, omitted from the dump; "core"); core + head centring is
    refused.
  - `model.LoRAGenerator`: `_init_core` (one zero-init M head, decoder_width → r², per module type / per module; float32
    masters `core_a` (r × in, Kaiming) and `core_b` (out × r, zeros); non-persistent identity buffer); `_apply` keeps the
    masters float32 when the generator is cast to bfloat16; `head_factors(name, decoded)` (shared by both
    parameterizations; returns (A expanded over the cohort, B @ (I + g))); `prompt_free_factors()`; core + per_type_bias
    is refused. Factor-mode numerics unchanged (refactor only).
  - GENDIAG (`diagnostics.py`): groups headM_w / headM_b / core_A / core_B; head static/dynamic split iterates the
    head's parts (A/B or M).
  - Reading controls (`gendiag/controls.py`): `special_factors` / `mean_decoder_factors` go through
    `prompt_free_factors` / `head_factors`, so they work for every parameterization.
- **Tests** `tests/unit/generator/test_amb_core.py` (15): dump identity; refused combinations; head/parameter shapes and
  zero init; zero heads ⇒ every prompt gets exactly B·A; formula M = I + g(x) recomputed by hand; A identical across
  prompts, B·M not; rank ≤ r; batched cohorts = serial; gradients reach A, B, heads, trunk only after heads move;
  detached-leaf routing = direct backward; bfloat16 keeps float32 masters and state_dict round trip is exact;
  prompt-free factors; factor-mode refactor identity; diagnostics groups; **end-to-end tiny DFlash campaign trains a
  core generator** (B moves, M heads saved, no A/B heads); GENDIAG runs on a core generator (update 1: only B has a
  gradient, as for a static LoRA). All pass.
- Recipes `examples/dflash-lora/newmix/amb_r64_{24k,100k}.yaml` (= generator r64 recipes + `parameterization: core`, new
  name / repo) and matrices `matrices/newmix{24k,100k}_amb_r64.yaml` (train, eval, test, OOD v4). Both resolve
  (`run_arm.py --dry-run`): 4,000 / 17,000 updates, `parameterization: core`.
- GPU smoke started (GPU 1): `newmix/smoke_amb_r64_24k.yaml`, 60 updates, validation at 30 / 60, no hub / W&B; log
  `/workspace/yusuf/runs/amb/smoke_train.log`.
