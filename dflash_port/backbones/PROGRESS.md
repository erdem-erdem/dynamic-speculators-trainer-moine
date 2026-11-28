# BACKBONES: progress

## 2026-11-26

- The user approved the plan. There are 8 backbone arms (M, A1, A2, A3, D3, C1, C2, C3) and 2 cross-apply contrastive runs on the big generator, with λ = 0.1 and λ = 0.05. All 10 runs are NEWMIX 24K, 3 epochs. The analysis protocol is accepted.
- D1 and D2 (target bank) are postponed and recorded in FUTURE_DIRECTIONS.
- `PLAN.md` written. No code yet.

## 2026-11-26 (implementation, tests, smoke)

### Code (commits 53748f6, cff1945)
- `src/speculators/generator/backbones.py`: `TokenLoRAGenerator` (PLAN §2) + 8 backbones (§3) + `build_generator`
  factory, wired into `engine.py`, `study.py`, `feedback_training.py`; `serving/bundle.py` refuses token backbones.
- `config.py`: `Architecture.backbone`, width, depth, heads, denoise_steps/sigma, checkpointing, condition_layers,
  unembed_multiplier (all omitted from the dump for `legacy`); `Optimization.contrastive_{weight,margin,microbatches}`
  (omitted at defaults).
- `campaign_train.py`: `Contrastive` + `contrastive_partners` (PLAN §4, partner uniform over the other episodes, I-1).
- `diagnostics.py` (token branch, I-11), `controls.py` (zbar/dbar skipped for token backbones).
- `tracking.py`: `TRAIN_METRICS_JSONL` env var writes per-update training metrics locally (observation only; used
  by the smoke, since smokes run without W&B).
- Decisions and deviations: PLAN §10 (I-1 … I-15).

### Tests
- New: `tests/unit/generator/test_backbones.py` (148: per backbone × {E = 1, 18} × {fp32, bf16} contract; identity at
  init; cohorts = serial and no leakage; several examples; constant twin; gradient routing; leaf routing = direct
  backward; bf16 masters + state round trip; checkpoint reload → identical next-step loss; seeded determinism incl. D3
  eval noise / noise_seed / eval_steps; 5 steps at lr 3e-2 stay finite; checkpointing changes no gradient; diagnostics
  groups; meta-device budget per part (§2.5); legacy dump and factory identity; serving refusal; tiny end-to-end
  campaigns for mlp, attn_cross, denoise, hyperconv; GENDIAG on a token generator; unembed multiplier) and
  `test_contrastive.py` (8: partners no fixed points / seeded / uniform; λ = 0 → identical checkpoint and metrics to
  the code path without the term; hinge zero once gap ≥ margin, no backward; active hinge → exact gradient into θ_i and
  −gradient into θ_π(i), none elsewhere; same/cross gap split and same share; end-to-end logging; serial path raises).
- `pytest tests/unit/generator tests/unit/scripts` (CPU): **967 passed, 13 skipped, 6 failed**; the 6 failures fail
  identically on the clean HEAD e5e48b0 (5 × `test_modal_prepare`: installed `modal` has no `App`; 1 ×
  `test_train_attention_100k` needs a visible CUDA device list). Backbone + contrastive files after the multiplier:
  156 passed.
- Legacy identity on the real recipes: `run_arm --dry-run` configuration digests of
  `newmix/{generator_pt256_kl_r64,amb_r64,static_kl_r64}_24k.yaml` equal those in the completed runs' records.

### GPU smoke (PLAN §6 step 7; 2 × H100, both free; 40 updates, NEWMIX 24K store, --no-wandb --no-hub)
- **Round 1 (multiplier 1, recipe lr 1e-4): every token backbone diverged** (clipped 95–97 % of updates, grad norm
  10²–10³, validation τ 5.987 → 1.1–5.9; D3 OOM at 80 GB). M probe 200 updates: §5 fallback lr 5e-5 + 200 warmup still
  diverges (99 % clipped, τ 5.847 at update 100); multiplier 1/32: τ 5.987 → 6.100 → 6.106. → PLAN §10 I-14, I-15.
  Archive: `/workspace/yusuf/runs/backbones/smoke/v1/`, `/workspace/yusuf/runs/dflash/smoke-backbones-v1/`.
- **Round 2 (unembed_multiplier 1/32 for all 8 arms, lr 1e-4, D3 checkpointing): all pass.** Update-0 validation τ =
  5.9872 for every configuration (= static r64 / base at update 0: identity at init). Contrastive row = round 1 (legacy
  generator unchanged by I-14). Table: `scripts/dflash_port/backbones/smoke_table.py`.

| arm | params total / backbone module / reader (M) | loss first 5 → last 5 | finite | clipped share | grad norm median | s/update (steady) | gen fwd+bwd ms | peak GPU GiB | val τ u0 → u40 |
|---|---|---|---|---|---|---|---|---|---|
| mlp | 359.2 / 319.1 / 16.8 | 0.4849 → 0.4730 (40 upd) | True | 0.05 | 0.390 | 2.36 | 797 | 31.1 | 5.9872 → 6.0850 |
| attn_self | 342.4 / 302.3 / 4.2 | 0.4848 → 0.4743 (40 upd) | True | 0.05 | 0.389 | 2.29 | 674 | 35.4 | 5.9872 → 6.0815 |
| attn_cross | 376.0 / 335.9 / 46.2 | 0.4849 → 0.4711 (40 upd) | True | 0.05 | 0.391 | 2.32 | 774 | 36.3 | 5.9872 → 6.0794 |
| attn_crossonly | 342.4 / 302.3 / 54.6 | 0.4849 → 0.4744 (40 upd) | True | 0.03 | 0.393 | 2.31 | 739 | 33.0 | 5.9872 → 6.0805 |
| denoise | 361.3 / 321.2 / 4.2 | 0.4849 → 0.4639 (40 upd) | True | 0.00 | 0.028 | 2.78 | 1362 | 22.7 | 5.9872 → 5.9901 |
| conv1d | 340.2 / 300.1 / 50.4 | 0.4849 → 0.4714 (40 upd) | True | 0.03 | 0.359 | 2.19 | 669 | 29.6 | 5.9872 → 6.0866 |
| conv2d | 339.1 / 299.0 / 35.7 | 0.4850 → 0.4766 (40 upd) | True | 0.05 | 0.383 | 2.27 | 641 | 25.7 | 5.9872 → 6.0846 |
| hyperconv | 339.8 / 303.9 / 2.8 | 0.4848 → 0.4729 (40 upd) | True | 0.05 | 0.356 | 2.95 | 1435 | 55.1 | 5.9872 → 6.0820 |
| contr0p1 | 448.8 (legacy) | 0.4849 → 0.4779 (40 upd) | True | 0.07 | 0.410 | 4.73 | 476 | 24.4 | 5.9872 → 6.0903 |
|  | contrastive_loss 0.0241; contrastive_gap 3.522e-05; contrastive_gap_same 6.651e-05; contrastive_gap_cross 2.899e-05; contrastive_active_frac 1; contrastive_same_share 0.1542 |

- s/update = GPU compute + data wait, mean over updates 6–40 (warm store cache); peak = `torch.cuda` max allocated.
- Learning rate per arm (§5, decided on the smoke): **1e-4 (recipe) for all 10 runs**; the 8 backbone arms use the
  readout multiplier instead of a lower lr (I-14).
- D3: stable but the slowest to move (grad norm 0.03, τ +0.003 in 40 updates): adaLN-Zero gates start at zero. Not a
  divergence, so no change (one lr per arm). Its update is 1.2× A1's (limit 2.5×), so K = 4 is kept.
- Contrastive (λ 0.1): hinge active on every episode at this stage (gap ≈ 3.5e-5 ≪ margin 0.05 · L_own); same-domain
  partner share 0.154 (expected ≈ 2/17 = 0.12 with balanced domains). **Cost: contrastive passes = +152 % GPU compute per
  update** (each episode is 1 row = 1 microbatch, so 2 extra forwards + 1 backward roughly double-to-triple the own
  pass), above the PLAN's +30–60 %; kept the simple version (I-10).
- Expected training time per run (4,000 updates + 17 validations of ≈ 2.2 min): backbones ≈ 3.1–3.9 h, contrastive
  ≈ 5.9 h. Two lanes: lane 0 ≈ 21 h, lane 1 ≈ 21 h, plus eval/test/OOD per run.

### Recipes, matrices, queue (PLAN §6 step 8)
- `examples/dflash-lora/backbones/{mlp,attn_self,attn_cross,attn_crossonly,denoise,conv1d,conv2d,hyperconv,contr0p1,contr0p05}.yaml`
  (+ `smoke_*.yaml`, `probes/`), generated by `scripts/dflash_port/backbones/write_recipes.py`.
- `examples/dflash-lora/matrices/backbones24k_<arm>.yaml` (train, eval, test, OOD v4) + `backbones24k_smoke.yaml`.
- **Dry-run: all 40 entries** (`run_arm.py --dry-run`, 10 runs × train/eval/test/ood) **rc 0, nothing unresolved**;
  `run_matrix.py --dry-run` on the 10 matrices rc 0.
- Queue: `scripts/dflash_port/backbones/queue_24k.sh` (not launched).

### Analysis tooling verified on smoke checkpoints (2026-11-26, 14:06–15:35; outputs `output/dflash-lora/backbones/smoke/`)
- Eval-mode reload (`run_arm --mode eval`, A1 smoke): score 0.448556 vs 0.448594 at end of training (batched-kernel
  noise, as AMB), status completed.
- `controls.py` on 6 token checkpoints (A1, M, D3, C1, C2, C3): 600 rows, all variants except zbar/dbar (skipped, logged);
  after 40 updates every Δ vs own is ≈ 0, as expected.
- `dynamism.py` on 6 checkpoints (≈ 40 ms generation per prompt for D3). D3 smoke: ρ 0.62, erank 598, η² 0.008 = the
  per-row denoising noise, not reading (probe below confirms); C2: ρ 0.015, erank 1.3, η² 0.66.
- `probes.py`: attention (A1: uniform ≈ 1/1286 to each condition token, own-key share 0.049 vs uniform 0.050, i.e.
  untrained), denoise (seed spread 0.74 > across-prompt 0.61; τ seeds 0–2 and K 1/2/4 within 5.814–5.820 on 60 rows),
  film (C1, C2: γ/β spread per block, kernel spectra), hyperconv (all 6 channels zeroed, Δτ ≤ +0.003; activation RMS
  per stage), mlp (per-token variance across prompts).
- `knockouts.py` (new, §7.4): token (A1 smoke, 60 rows) and **legacy** (the trained NEWMIX 24K big generator, 60 rows:
  mean:o_proj −0.027, static:o_proj −0.093, mean:all −0.031); run dir untouched.
- New unit tests `tests/unit/scripts/test_backbones_analysis.py` (6, pass): dynamism statistics = dense definitions
  (ρ, dynamic share, η², erank, k90, spectrum), static LoRA → zero dynamism (fixed a round-off edge case: k90/erank of a
  zero-variance set are now 0), pure routing → η² = 1, grouping by type/layer, knockout dense pairs exact, probe helpers.
- Note: editing `analysis_queue.sh` while a copy ran made that copy fail at its last line (bash reads scripts lazily);
  all its steps had finished. Running scripts are not edited from now on.

### Training queue launched (2026-11-26 15:40 UTC, commit 6b413f2; user's go 2026-11-26)
`nohup scripts/dflash_port/backbones/queue_24k.sh > /workspace/yusuf/runs/backbones/queue.log 2>&1 &`
Lanes: GPU 0 mlp → contr0p1 → attn_cross → conv1d → denoise; GPU 1 attn_self → contr0p05 → attn_crossonly → conv2d →
hyperconv. W&B project dyn-spec-dflash-v1 (prefix dflash-), HF private repos `erdem-erdem/dyn-spec-dflash-<name>`.

### Training progress
- 19:27 / 19:31 UTC: **M and A1 complete** (train, eval, test, OOD all `completed`). Validation τ every 250 updates:
  M 5.987 → 6.119 (250) → 6.136 (500) → … → 6.234 (4,000); A1 → 6.230 (4,000). (A·M·B reference at 250 / 500: 6.142 /
  6.162.) Training ≈ 3.5–3.9 h each with two runs sharing the host. HF push (private) started by run_lane.
- Then GPU 0: contr0p1, GPU 1: contr0p05 (≈ 6 h each).
- 19:32: analyses (controls, dynamism, knockouts, probe) for M, A1 and the generator references (big generator, A·M·B)
  started on GPU 0 next to the training (`SHARE=1`, analysis capped at 45 % of GPU memory; log
  `/workspace/yusuf/runs/backbones/analysis_a.log`). The references are re-analysed with the same tools so every arm
  has identical analyses.

### Interim results (2026-11-27 04:00 UTC; 6 of 10 runs; `output/dflash-lora/backbones/report/analysis_partial.json`)
- Test τ (1,200 rows): static r64 6.102, A·M·B 6.131, big generator 6.163; **M 6.106, A1 6.105, A2 6.109, A3 6.106**;
  contrastive λ 0.1 6.158, λ 0.05 6.165. M − big generator −0.057 [−0.072, −0.042]; contrastive − big generator
  within noise (λ 0.05 +0.002 [−0.006, +0.011]).
- Reading controls / dynamism (600 validation rows): M and A1 are effectively static (swap_same, mean ≈ 0; dynamic
  share 0.05 / 0.002; effective rank ≈ 1). A2 builds some prompt dependence (ρ 0.51, swap_cross −0.026, erank 4.0),
  still below the big generator (ρ 0.56, swap_cross −0.074, erank 4.3). Contrastive λ 0.05 raises dynamism (ρ 0.67,
  swap_same −0.023 vs −0.015, erank 4.7) at equal τ.
- The big generator's **mean** LoRA (6.253 validation) already beats static r64 (6.228) and every backbone arm (own
  6.230–6.237): its prompt-independent part, trained through the heads, ends better than a directly trained static
  LoRA. The backbone arms' static path is trained exactly like a static LoRA.
- **Comparability (decision, PLAN §10 I-16):** the 8 backbone arms share skeleton, multiplier, lr and data, so they stay
  unchanged (internally comparable). Versus the big generator two confounds remain: the static-part training and the
  1/32 readout scale. Proposed ablation M with `unembed_multiplier` 1/8 is prepared (recipe, smoke, matrix) but **not run**:
  starting an 11th training was blocked by the session's permission check; left for the user.

### All 10 runs complete (2026-11-27)
| Run | Matrix done (UTC) | Train h | Test τ | HF (private) |
|---|---|---|---|---|
| M | 11-26 19:27 | 3.45 | 6.106 | erdem-erdem/dyn-spec-dflash-newmix24k-bb-mlp-r64-3ep-kl |
| A1 | 11-26 19:31 | 3.49 | 6.105 | …-newmix24k-bb-attn-self-r64-3ep-kl |
| CT 0.05 | 11-27 00:30 | 4.69 | 6.164 | …-newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p05 |
| CT 0.1 | 11-27 00:31 | 4.78 | 6.158 | …-newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p1 |
| A2 | 11-27 03:53 | 2.95 | 6.109 | …-newmix24k-bb-attn-cross-r64-3ep-kl |
| A3 | 11-27 03:54 | 3.00 | 6.106 | …-newmix24k-bb-attn-crossonly-r64-3ep-kl |
| C2 | 11-27 07:31 | 3.30 | 6.109 | …-newmix24k-bb-conv2d-r64-3ep-kl |
| C1 | 11-27 07:38 | 3.41 | 6.107 | …-newmix24k-bb-conv1d-r64-3ep-kl |
| C3 | 11-27 11:47 | 3.79 | 6.105 | …-newmix24k-bb-hyperconv-r64-3ep-kl |
| D3 | 11-27 12:06 | 4.01 | 6.108 | …-newmix24k-bb-denoise-k4-r64-3ep-kl |

- Queue finished with status 0 (12:06). Every run: `run_record_{train,eval,test,ood}.json` status completed; W&B runs
  `dflash-<run>-gseed42` in `dyn-spec-dflash-v1`; HF pushes all confirmed (`"private": true` in each push log).
- Analyses (identical tools for the 10 runs and the two generator references, big generator and A·M·B): controls,
  dynamism, knockouts for all 12; mechanism probes for the 8 token arms. Two controls runs (C1, D3) first failed with
  OOM while sharing a GPU with an evaluation (the 45 % cap protected the evaluation) and were rerun on a free GPU.
- Final numbers: `output/dflash-lora/backbones/report/{analysis,report}.json`; tables
  `scripts/dflash_port/backbones/report_tables.py`; report `reporting/dflash/BACKBONES.md`.
- **Results page:** https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj (source `reporting/dflash/pages/backbones/`).
- Not done (and why): the readout-scale ablation (M with multiplier 1/8) is prepared but not run: an 11th training was
  outside the 10 requested and the session's permission check blocked it. Push to GitHub: the provided token was refused
  (403), so all commits are local on `main`.

### 2026-11-28: "Where the learning went" analyses added (user request)
- The user pointed out that the requested analysis methods of the EAGLE3 generator-dynamics page (ρ per projection,
  capacity / directions used vs available, prompt information incl. null condition and condition geometry, which part
  lowered the loss, reading-side starvation) were missing. They were not in PLAN §7 and the page had not been read.
- Implemented `scripts/dflash_port/backbones/posthoc_dynamics.py` (+ `posthoc_queue.sh`, 3 new tests in
  `tests/unit/scripts/test_backbones_analysis.py`, 9 pass) and ran it on the 10 runs + big generator + A·M·B (12/12,
  outputs `output/dflash-lora/backbones/posthoc/`). Report §2.8, page section "Where the learning went" (version 2).
- Findings during implementation: (1) the evaluation "loss" metric and the training objective both end *higher* than the
  base drafter while τ improves, for every arm incl. static, so a loss-drop split is not meaningful; the main split is of
  the τ gain. (2) A straight-path gradient integral had residuals larger than the change; replaced by an exact Shapley
  split over role groups. (3) Trunk and writing (and C3's reading ramp and body) only act jointly, so their sum is shown.
- Not possible post hoc: ρ over training and update ratios per 250-update window (no per-update logging during the
  runs). They need the runs retrained with instrumentation.
