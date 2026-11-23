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
- Full generator unit suite: **414 passed, 10 skipped, 0 failed** (14.5 min). Committed `f004b08`.
- **GPU smoke training passed** (GPU 1, 24K store, 60 updates, 06:25–06:32):
  - Generator parameters **23,609,536** (A,B 8,519,680 + M heads 4,210,688 + trunk), vs 448,790,720 for the generator
    r64.
  - Per update: generator forward ≈ 15–30 ms, generator backward ≈ 26–32 ms (current generator r64: ≈ 677 / 32 ms);
    drafter forward / backward ≈ 430 / 390 ms as before; steady wall ≈ 1.4–2.9 s per update with a cold store cache.
  - Validation score (full_acc, pooled): 0.4447 (update 0) → 0.4448 (30) → 0.4487 (60): it learns from the base.
  - Checkpoint saved; host RSS grows with the activation cache, as in the other runs.
- Next: eval-mode reload (`run_arm.py --mode eval`) and reading controls (`--quick`, 10 rows per domain) on the smoke
  checkpoint.
- **Eval-mode reload passed:** `run_arm.py --mode eval` on the smoke checkpoint: validation score 0.448733 vs 0.448739 at
  the end of training (batched-kernel noise), status completed.
- **Reading controls run on a core generator** (`controls.py --quick`, 600 validation rows, 443 s): own τ 6.102;
  swap_same +0.001, swap_cross −0.002, zbar +0.001, mean +0.004 (all ≈ 0 after 60 updates: M is still ≈ constant),
  bias_only −0.085 (dropping the head-weight part W·d removes the shared M learned so far, as for factor heads).
  Output `output/dflash-lora/amb/smoke_controls.json`.
- **Ready to train.** Commands (both GPUs; each lane: train → eval → test → OOD v4):
  `nohup scripts/dflash_port/run_lane.sh 0 /workspace/yusuf/runs/amb/lanes examples/dflash-lora/matrices/newmix24k_amb_r64.yaml > /workspace/yusuf/runs/amb/lanes/lane0.log 2>&1 &`
  and `... run_lane.sh 1 ... newmix100k_amb_r64.yaml > .../lane1.log` (both sizes in parallel, one per GPU; host RAM held
  ≈ 354 GB with two lanes in the NEWMIX runs, within the 512 GB limit). W&B names come from the
  recipes (`dflash-newmix{24k,100k}-amb-attn-r64-3ep-kl-pt256-gseed42`). Expected time: 24K ≈ 2 h, 102K ≈ 8.5 h
  (drafter-bound; the generator is now ≈ 45 ms of each update).
- Caveats: HF public storage is full, so the model pushes will fail until space is freed (models ≈ 95 MB each in fp32
  A/B + bf16 trunk). The GENDIAG offline summary scripts (`gendiag/internals.py`, `summarize_diag.py`) still read A/B
  heads only; not needed for training or controls.

## 2026-11-21 (later): trainings (user mandate: AMB r64 + full fine-tune, 24K and 102K, end to end)

- User freed ≈ 160 GB on HF. Retried pushes: **102K static and 102K generator models now on HF** (push_retry2, exit 0).
- **AMB lanes started 08:14** (`/workspace/yusuf/runs/amb/lanes`): GPU 0 `newmix24k_amb_r64.yaml`, GPU 1
  `newmix100k_amb_r64.yaml` (train → eval → test → OOD v4; HF publish after each matrix). ETA 24K ≈ 2 h 50 (shared GPU),
  102K ≈ 12 h at the first updates' pace.
- **Full fine-tune implemented** (`arm: full_finetune`, commit `0a80692`): job arm `fresh_lora` + `full_finetune: true`;
  `start_full_finetune` freezes the adapters at B = 0 and trains every drafter weight except verifier-owned tensors
  (embeddings, LM heads, verifier norm) as float32 masters under bf16 autocast: **1,048,626,432 parameters** (fc, 5
  layers, norms — exactly the released drafter checkpoint). `check_trainable` verifies the set; the checkpoint holds
  those weights; offline eval reloads them and skips the (meaningless) adapter coefficient sweep. Unit test: training
  path, frozen zero adapters, float32 checkpoint, optimizer moments non-zero, eval reproduces training validation.
- **LR probe** (the LoRA LR does not transfer to full weights): 300 updates on 24K at lr 1e-5 / 3e-5 / 1e-4 (W&B
  f6ccf137e52d7c91, ab38243b136c6ecd, …), next to the AMB lanes with a 24 GiB RAM cache; selection on validation
  (the test split stays untouched). GPU memory with an AMB lane + a probe: 74 / 80 GB.
- **LR probe result** (24K, validation full_acc pooled, updates 0 / 150 / 300): 1e-5 0.4449 / 0.4482 / 0.4508; 3e-5
  0.4449 / 0.4513 / 0.4536; 1e-4 0.4449 / 0.4527 / 0.4541. **Chosen lr 3e-5** (constant after 100 warmup updates, as the
  other arms): within 0.0005 of 1e-4 at 300 updates with the gap closing, at 1/3 of the step, for runs 13–57× longer
  on 1.05B weights (a short probe favours large LRs). Unit suite after the full-FT change: 415 passed, 10 skipped.
- **Schedule (minimise wall time):** GPU 1: AMB 102K (since 08:14) + full FT 24K beside it (since 09:08, RAM cache
  48 GiB; GPU 1 at 75 / 80 GB, host RAM ≈ 410 GB); GPU 0: AMB 24K (since 08:14) → full FT 102K (queued,
  `/workspace/yusuf/runs/fullft/queue_gpu0.sh`). AMB reading controls queued on GPU 1
  (`scripts/dflash_port/amb/queue_controls.sh`). W&B: full FT 24K fc2896cf90aa1c76.
- Full-FT eval fix (before any full-FT eval ran): per-row validation records (`record["validation"]`), since the
  adapter coefficient sweep that holds them for LoRA arms is skipped. `analysis.py` now includes AMB and full FT
  (vs base, vs static, vs generator, full FT vs AMB, 102K vs 24K).
- **AMB 24K trained (10:56, 4,000 updates, 2 h 42).** Validation score 0.4568 (static r64 0.4555, generator r64
  0.4589); eval reload 0.456771 vs 0.456778 (flagged "not reproduced" only by the exact-match check; bf16 noise, as in
  the smoke). Coefficient sweep peaks at coef 2 (= the trained scale). **Test 0.4476** (static 0.4460, generator
  0.4498): AMB sits between static and the big generator at 24K, as the PLAN expectation predicted (no rank > 64 gain).
  Paired CIs follow in the analysis. OOD v4 running 11:07.
- **AMB 24K lane done 11:10** (OOD v4 included); **HF push done** (`erdem-erdem/dyn-spec-dflash-newmix24k-amb-attn-r64-3ep-kl-pt256`,
  hub.json). Partial analysis (300 resamples, scratch): test Δτ vs static **+0.029 [+0.018, +0.041]**, vs generator
  −0.032 [−0.045, −0.019]; validation +0.035 / −0.027. AMB keeps about half of the big generator's lead over static
  at 24K with 5 % of its parameters.
- **Full FT 102K started 11:10 on GPU 0** (queue script), RAM cache 120 GiB; ≈ 2.2–2.4 s/update alone on the GPU,
  ETA ≈ 22:00 + evals. Host RAM 408 / 512 GB steady with three trainings.
- **Comparison page built** (`scripts/dflash_port/amb/page/index.html`, data from `export_compare.py`, injected
  JSON): method / setting / generator-trunk diagrams, τ dumbbell 24K vs 102K, forest vs base, full table, pairwise
  matrices, per-domain and OOD heatmaps, training curves, reading controls, cost table, findings. Rendered once with
  headless Chromium (no console errors, no horizontal overflow at 400 px). Published after all runs finish.
- **Full FT 24K lane done 12:36** (train 3 h 28 on a shared GPU, eval reproduces training validation exactly, test,
  OOD). Scores: validation 0.4623, test 0.4534, OOD 0.4879. Partial paired analysis (300 resamples, scratch), test Δτ:
  vs base **+0.358** (+7.4 % AR), vs static +0.116 [+0.099, +0.131], vs generator **+0.055 [+0.037, +0.070]**, vs AMB
  +0.086. OOD: full FT vs static +0.040, vs generator +0.059; AMB vs static −0.023 [−0.038, −0.009] on OOD (AMB's
  in-domain gain does not carry to OOD at 24K). At 24K, full fine-tuning is the strongest arm on every split.
- AMB 24K reading controls started 12:37 on GPU 1 (after the full FT 24K lane freed memory). HF push of full FT 24K
  (≈ 4.2 GB fp32 weights) running in the background.
- **Full FT 24K on HF** (`erdem-erdem/dyn-spec-dflash-newmix24k-full-ft-3ep-kl` @ 823ea432, 12.6 GB incl. fp32 weights
  and optimizer state).
- **AMB 24K reading controls done 12:53** (`output/dflash-lora/amb/controls/controls_24k.json`, 600 validation rows):
  own τ 6.254; same-domain swap −0.011 [−0.018, −0.005]; cross-domain swap −0.034 [−0.045, −0.025]; domain-mean ΔW
  −0.003; global-mean ΔW −0.018; prompt-free (M = I + c) −0.177. Same reading as the big generator at 24K (centroid
  −0.001, global mean −0.029, cross swap −0.074): **a domain router**, with a smaller routing part (about 0.015–0.02 vs
  0.03) since all its updates share one rank-64 subspace.
- **AMB 102K done 19:02 (2026-11-21)**: validation 0.4611, test 0.4528, OOD 0.4862; HF 310 MB. Controls 19:03–19:19.
- **Full FT 102K done 22:25**: validation 0.4698, test 0.4610, OOD 0.4917; HF 12.7 GB.
- **2026-11-23: final analysis** (`analysis.py --resamples 5000`, CPU only; GPUs busy with the user's vLLM), export
  (`export_compare.py`, nothing missing), report `reporting/dflash/AMB.md`, page published
  https://claude.ai/artifact/JVxwajH7b73psoDGtBf4pJ (render-checked in headless Chromium, light 1280 px / dark 400 px).
  102K test Δτ vs base: full FT +0.502, generator +0.413, AMB +0.359, static +0.278. AMB − static +0.081
  [+0.066, +0.096]; full FT − generator +0.089 [+0.071, +0.107] (OOD +0.084).
