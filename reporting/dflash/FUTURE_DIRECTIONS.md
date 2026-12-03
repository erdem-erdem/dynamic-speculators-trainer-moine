# Future directions and experiment ideas: one index (2026-11-23)

This file collects every future direction, next experiment and open question raised so far: in the reports, the plans
and the user's notes. Each item gives its source, so the reasoning and details are one click away. Status values:

- **done**: run, with the report that has the result;
- **partly**: some variant was run;
- **open**: not run.

Nothing here is scheduled. The user decides what runs next (see `dflash_port/EXPERIMENT_MATRIX.md`).

## Where things stand (measured, for context)

- **NEWMIX test, Δτ vs base drafter at 102K / 24K** ([AMB.md](AMB.md)):

  | Arm | 102K | 24K |
  |---|---|---|
  | full fine-tune | +0.502 | +0.358 |
  | big generator r64 | +0.413 | +0.303 |
  | A·M·B generator r64 | +0.359 | +0.272 |
  | static LoRA r64 | +0.278 | +0.242 |

  The ranking is the same at both sizes, and every pair is significant on test.
- **Out of distribution, the generators roughly tie static LoRA** ([NEWMIX.md](NEWMIX.md), [AMB.md](AMB.md)). Full FT leads there too.
- **Both generators act as domain routers.** Swapping in the domain-mean ΔW costs A·M·B −0.005 τ at 102K, which is not significant.
- **On Nemotron data, high-rank static LoRA beat every generator** ([ABL24K.md](ABL24K.md), [MIX100K.md](MIX100K.md)), and the generators did not read their prompts ([GENDIAG.md](GENDIAG.md)).

## 1. Immediate next steps after AMB + full FT (open)

| Idea | Why | Source |
|---|---|---|
| Generator (A·M·B or big) on top of the full-FT drafter | Full FT is the strongest arm. Does dynamism add to it, as residual routing? | [AMB.md](AMB.md) "Next", `dflash_port/amb/TODO.md` |
| High-rank static LoRA (r256 / r512) on NEWMIX 102K | Static r64 is rank-matched, not parameter-matched. On Nemotron, rank closed the generator gap | [NEWMIX.md](NEWMIX.md), [AMB.md](AMB.md) |
| Diagonal core M = diag(1 + s(x)) (C-diag, G3, R21) | The smallest dynamism. It needs SVD-aligned A, B to be meaningful | user 2026-11-21, `dflash_port/amb/TODO.md`, [plan_new_directions](experiment_suggestions/plan_new_directions_2026-11-18.md) §4 |
| Low-rank core M = I + U(x)V(x)ᵀ, k = 4 (C-lowrank) | An ablation between diagonal and full M | same |
| Core on a frozen static r512 basis (C-full / C1) | Tests whether dynamism adds to rank | [future_core_matrix_generator](experiment_suggestions/future_core_matrix_generator.md) §1.8, §5 |
| Per-module generator heads on NEWMIX | A follow-up the user mentioned; the NEWMIX runs used shared or per-type heads | [NEWMIX.md](NEWMIX.md) |
| Seeds (2–3) for the finalists | Every comparison has one seed per arm; Nemotron gaps were at seed-drift size | every report's Limits; roadmap R13; future_suggestions A4 |
| Serving benchmark (P5): vLLM tok/s for base / static / generator / full FT | All τ numbers are offline. Per-request LoRA generation, merge cost and batching are unmeasured | [P5.md](P5.md), roadmap R14, future_suggestions F |

## 2. Generator architecture

**Backbone comparison (done 2026-11-27):** 8 backbone arms (MLP, 3 attention, end-to-end denoiser, 3 convolution) plus 2 cross-apply contrastive runs on the big generator: [BACKBONES.md](BACKBONES.md), plan [dflash_port/backbones/PLAN.md](../../dflash_port/backbones/PLAN.md). Result: all 8 operations ≈ static LoRA and −0.05 τ vs the big generator (no operation differs from another); contrastive λ 0.1 equals the big generator in τ and is the first generator to beat its domain-centroid LoRA. Follow-ups from it:

| ID | Idea | Status | Source |
|---|---|---|---|
| BB-F1 | Token backbone M with readout multiplier 1/8, then 1/4 | **prepared, not run** (`examples/dflash-lora/backbones/mlp_um8.yaml`, matrix `backbones24k_mlp_um8.yaml`) | **Caused by:** multiplier 1 diverged in every token arm, 1/32 left them static (ρ_v 0.002–0.29, 59–96 % of the τ gain from A0/B0). The readout scale is untested between those two points. BACKBONES §2.8, PLAN §10 I-16 |
| BB-F2 | Constant-input twin of the big generator (same heads, no prompt) | idea | **Caused by:** the big generator's *mean* LoRA beats static r64 by +0.025 and every token arm; its static part lives in the head weights (static-part Shapley ≈ 0, prompt path 82–84 %). Tests whether training the average adapter *through* a zero-initialised head is what helps, independent of reading. BACKBONES §2.2, §2.8 |
| BB-F3 | Static LoRA parameterised through a zero-initialised head ("head-path static") | idea | **Caused by:** BB-F2's question in its cheapest form: if a head-path static LoRA reaches the big generator's mean-LoRA τ, the generator's lead over static is an optimiser effect, not prompt reading. BACKBONES §3 |
| BB-F4 | Token arms with the static path trained through the backbone (drop A0/B0, or freeze them at the static-r64 solution) | idea | **Caused by:** in the token arms A0/B0 absorb 59–96 % of the gain and the prompt path stays small. Removing the free static path forces the backbone to carry the average adapter (as the big generator's heads do). BACKBONES §2.8 |
| BB-F5 | Second seed of contrastive λ 0.1 and of the big generator | idea | **Caused by:** λ 0.1 is the only arm passing the reading gate (centroid −0.049*), with an abrupt specialisation at ≈ update 2,500 (train gap 0.016 → 0.30) and extreme loss gaps (other-domain +0.666, same-domain +0.077). One seed. BACKBONES §2.2, §2.8 |
| BB-F6 | Contrastive λ sweep above 0.1 (0.2, 0.4) and same-domain-only negatives | idea | **Caused by:** λ 0.05 stayed a domain router (gap 0.009); λ 0.1 crossed into prompt-level specialisation without τ cost. Same-domain partners were only 16–17 % of pairs, so the push beyond the domain is weak; same-domain negatives target exactly the missing within-domain reading. BACKBONES §2.2 |
| BB-F7 | Contrastive loss on A·M·B and on the best token arm (A2) | idea | **Caused by:** the loss is generic (works with any generator) and raised ρ on the big generator (0.20 → 0.33 for v) at equal τ; A·M·B and A2 are the low-dynamism arms that read at all. BACKBONES §2.3 |
| BB-F8 | Faster reader: per-group lr (reading ×4 / ×16) or condition dropout with a learned null condition | idea | **Caused by:** the reading side's last update is 0.30–0.59 × the writing side's in the big generator, A·M·B, contrastive, A2, A3, M and C3 (starved). C1, C2, D3, A1 are not starved and still do not read, so this alone is not expected to be enough. BACKBONES §2.8 |
| BB-F9 | Richer condition: earlier verifier layers with their own projection, more prompt positions (last 16 tokens, prompt mean), or a perceiver over the prompt | idea | **Caused by:** every reader relies almost only on verifier layer 4 (A2 cross-attention 53–55 %, zeroing layer 4 in C3 −0.041 τ, other layers ≤ 0.006); the condition is mostly a domain label (domain probe 0.68–0.89, condition PR 2–4). BACKBONES §2.5, §2.8 |
| BB-F10 | Objective that tracks τ: train-time loss on acceptance (e.g. LK-hybrid / acceptance-weighted KL) | idea | **Caused by:** the drafter's KL + D-PACE ends *higher* than the base drafter's for every arm (static included) while τ rises 0.23–0.30; loss and τ disagree in this setup, so the generator is optimised on a quantity that does not reflect the goal. BACKBONES §2.8 |
| BB-F11 | Longer training (6–9 epochs) for the best two arms | idea | **Caused by:** every validation curve still rises at update 4,000. BACKBONES §2.1 |
| BB-F12 | Retrain one arm with full training-time instrumentation (loss-change allocation, update ratios per 250 updates, ρ every 250) | idea | **Caused by:** these trajectory measurements (requested protocol) cannot be recovered post hoc; one instrumented run of the big generator and of A·M·B gives the curves the post-hoc analysis cannot. BACKBONES §2.8 |
| BB-F13 | Drop D3 and C3 from further work unless their readout is changed | idea | **Caused by:** D3's spread is noise (seed spread 0.29 = across-prompt spread, τ invariant to seed and K); C3's condition collapses to one direction (condition PR 1.0, domain probe 0.47). Neither reads the prompt. BACKBONES §2.5, §2.8 |

| ID | Idea | Status | Source |
|---|---|---|---|
| BB-D1 | Weight-space diffusion: DiT on the 1,280 rank-row tokens, DDPM x₀, DDIM sampling | **postponed: needs a target bank** (how to generate the per-prompt LoRA bank is undecided: big-generator outputs, per-cluster fine-tunes, or per-prompt TTT) | user 2026-11-26, backbones PLAN §3.1 |
| BB-D2 | Wide VAE (latent ≥ 1,024 per token) + latent DiT (D2NWG recipe) | **postponed: needs a target bank** | same |

Literature review and small-generator designs W1–W10 (Zhyper-diag, Mix-K at static parity, T2L-S, MoEGen one-factor, bilinear prompt-covariance core, Perceiver core, drafter memory tokens, session generator, learned TTT step): [WEIGHTGEN_LIT.md](WEIGHTGEN_LIT.md).

| ID | Idea | Status | Source |
|---|---|---|---|
| G2 / C-joint | Dynamic core ΔW = B·M(x)·A, A and B trained jointly | **done** (A·M·B r64, [AMB.md](AMB.md)): 5 % of the big generator's parameters, about 60 % of its lead over static | future_suggestions §7, core-matrix doc |
| G3 / C-diag, C-lowrank | Diagonal and low-rank cores | open (§1) | as above |
| C-full | Core on a frozen static r512 SVD basis, one head shared by all 20 modules | open | plan_new_directions §4 |
| G1 / R22 | Basis-LoRA mixture: ΔW = LoRA₀ + Σ cᵢ(x)·LoRAᵢ with a tiny router | open | future_suggestions §7, roadmap §2.5 |
| Mix-K | Weights over K static experts, initialised from per-domain static LoRAs | open | plan_new_directions §4 |
| G4 | Generate only one factor, keep the other static | open | future_suggestions §7 |
| G5 / H-S (T2L-S) | Low-rank or rank-wise heads (Text-to-LoRA style), about 1M head | open | future_suggestions §7, plan_new_directions §4, core-matrix doc §2, §5 |
| R19 | Tiny existing generator (W = 4–64), parameter-matched to statics at 5 / 10 / 20 / 50M | partly: sizes 66M–2.2B made no difference ([GENDIAG.md](GENDIAG.md), [ABL24K.md](ABL24K.md)); the matched-budget grid was not run | roadmap §2.5 |
| R23 | Category router: 4 learned LoRAs selected by the true label | open | roadmap §2.5 |
| — | Smaller encoder input projection: 20,481 → 512 dominates once the heads are small | open | plan_new_directions §4 |
| — | Static path plus residual: ΔW = W_static + g(x), g regularised | partly: the hybrid, centred heads and gate ([GENDIAG.md](GENDIAG.md)); A·M·B is a related form | future_suggestions D, [ABL24K.md](ABL24K.md) |
| — | Hybrid with a lower learning rate on the generator heads, so its static path matches a standalone static | open | [MIX100K.md](MIX100K.md), `notes_to_myself.txt` |
| — | Generator on top of a high-rank static (static r512 plus a small dynamic residual) | open | [ABL24K.md](ABL24K.md) |
| — | Generators that emit r256–r512 with narrower codes | open | [ABL24K.md](ABL24K.md) |
| — | Per-layer α_l; Bias-HyperInit scale check | open (low expected value) | core-matrix doc §5 |
| — | Twin with a learned constant M for every core arm | partly: twins for the 24K generators ([GENDIAG.md](GENDIAG.md)); A·M·B was read with the z̄ and bias-only controls instead | plan_new_directions §4 |

## 3. Making the generator read its prompt (training side)

| Idea | Status | Source |
|---|---|---|
| Swap-margin loss: hinge on L(own) − L(same-domain swap) + margin | open | plan_new_directions §5, collapse plan |
| Condition dropout plus guidance: ΔW(∅) + w·(ΔW(x) − ΔW(∅)) | open | plan_new_directions §5 |
| Reconstruction pretraining (T2L mode): regress onto per-domain statics, then fine-tune end to end (R24, factor distillation) | open | plan_new_directions §5, roadmap R24, core-matrix doc §5 |
| Centred dynamic part on a frozen static base, gate starting closed | partly: centred heads read a little, with no net gain ([GENDIAG.md](GENDIAG.md)) | plan_new_directions §5 |
| Reading controls as a pass/fail gate on every arm (own > same-domain swap, own > twin, beats matched static) | **done** as a measurement for NEWMIX / A·M·B. Both generators fail the "beats domain-mean ΔW" part | [AMB.md](AMB.md), [NEWMIX.md](NEWMIX.md) |
| fp32 generator trunk (bf16 swallows trunk updates) | **done**: no gain ([GENDIAG.md](GENDIAG.md)) | collapse plan |

## 4. Conditioning

| Idea | Status | Source |
|---|---|---|
| Per-layer RMS / z-score normalisation of the prompt summary (C1) | open | future_suggestions C, roadmap §2.5 |
| Mean or attention pooling over prompt tokens instead of the last token (M8) | open (needs code) | future_suggestions C, [M8.md](M8.md) |
| K same-category rows pooled (EAGLE-3 style) | done at 4K: small hint ([M6.md](M6.md)) | future_suggestions C |
| Response-so-far conditioning: regenerate every N tokens (C4, R29) | open | future_suggestions C, roadmap R29 |
| Chunked LoRA refresh during long generations (prompt + last X tokens; EMA / gated blend; accept-history conditioning; Perceiver over a window) | open; only after a reading-verified win over static | [future_chunked_lora_refresh](experiment_suggestions/future_chunked_lora_refresh.md) |
| Block-level routing: mixture-of-LoRA-experts per DFlash block (G6, R27) | open | future_suggestions §7, roadmap R27, ANALYSIS24K #3 |
| Learned per-prompt scale (R28). M4's per-row oracle coefficient was worth +0.06–0.10 τ; check first on validation → test | open | roadmap R28, [M4.md](M4.md) |
| Doc-to-LoRA Perceiver / token-level conditioning | open (highest cost) | core-matrix doc §3, §5 |
| Long horizon, parked 2026-12-03 (user: not now): **incremental refresh** ΔW_t = ΔW_{t−1} + G(window_t, ΔW_{t−1}), a learned update rule; needs unrolled training | parked | longhorizon chat 2026-12-03; `dflash_port/longhorizon/ROADMAP.md` |
| Long horizon, parked: **LoRA-bank mixing**, the generator outputs only mixing weights over K learned LoRAs; a refresh re-mixes | parked | same |
| Long horizon, parked: **drafter-error input**, give the generator where the drafter was rejected in the recent window (free from verification) | parked | same |
| Long horizon, parked: **window-reading generator**, learned queries cross-attend over the window's states and output the LoRA | parked | same |
| Long horizon, parked: **triggered refresh**, refresh when acceptance drops instead of every P tokens | parked | same |
| Long horizon, parked: **position-only baseline** ΔW(t), and a static LoRA trained on long traces, as the bars a window-conditioned generator must beat | parked | same |

## 5. Bounds and positive controls (is there anything to learn?)

| Idea | Status | Source |
|---|---|---|
| Per-category / per-domain static LoRAs routed by label: the routing ceiling (A1) | open. The domain-mean ΔW control gives a partial answer: the generators route by domain | future_suggestions A1, MIX24K, ANALYSIS24K #2, plan_new_directions §6 |
| Transfer matrix: domain i's static scored on domain j (P1 screen) | open | plan_new_directions §7 |
| Per-prompt oracle LoRA (in-sample ceiling, about 50 rows) | open | future_suggestions A2, [GENDIAG.md](GENDIAG.md) Open |
| Prompt-only test-time training: a LoRA fitted on the prompt tokens | open | future_suggestions A3 |
| Positive control: thinking vs non-thinking responses (R25 / B1) | open | roadmap R25, future_suggestions B, [MIX100K.md](MIX100K.md) |
| Style or format tags, synthetic (R26 / B2) | open | roadmap R26 |
| Multilingual language × task grid | parked | plan_new_directions §8 |
| Super-NaturalInstructions long-output tasks as a "many tasks" axis | parked | plan_new_directions §8 |
| A new dataset where the adaptation depends on the prompt | **done**: NEWMIX, 6 domains. The generator beats static in distribution, not OOD | [NEWMIX.md](NEWMIX.md) |

## 6. Drafter objective, data and labels (static first; transfers to every arm)

| ID | Idea | Status | Source |
|---|---|---|---|
| R1 | KL without D-PACE weights | open | roadmap §1.1 |
| R2 | D-PACE weights from CE confidence (upstream definition) | open | roadmap §1.1, PERTURB24K #1 |
| R3 / D3 | τ-aligned loss: maximise Σₖ Πⱼ≤ₖ pⱼ | open (highest priority in ANALYSIS24K / PERTURB24K) | roadmap, ANALYSIS24K #1, future_suggestions D |
| R4 | Early-slot weighting (γ 0.8 / 0.9) | open | roadmap, PERTURB24K #2 |
| R5 | Prefix-protection term (don't break correct prefixes) | open | roadmap |
| R6 | Greedy-path labels only | open | roadmap |
| — | Label gate on high-rank statics | partly: gate on r32 ([ABL24K.md](ABL24K.md), OOD +0.028) | ABL24K |
| R7 | More data (100K) | **done** ([MIX100K.md](MIX100K.md), NEWMIX 102K) | roadmap |
| R8 | Greedy-path, tie-aware evaluation (about 20 % of misses are not drafter errors) | open | roadmap, ANALYSIS24K #5 |
| R9 | Greedy-regenerated responses (temperature 0) as training data | open | roadmap |
| — | Target weak domains (chat, summarisation) | partly: NEWMIX domains | future_suggestions E |

## 7. Capacity, placement and step control

| ID | Idea | Status | Source |
|---|---|---|---|
| R10 | Full fine-tune with an LR sweep | **done**: short validation probe picked 3e-5; full FT is the best arm ([AMB.md](AMB.md)). Broader sweep and LoRA LR re-sweeps open | roadmap, PERTURB24K #3 |
| R11 | Static `fc` (+ MLP) adapter | open (D4 tested `fc` only inside the generator) | roadmap, ANALYSIS24K #4 |
| R12 | Trust-region / line-searched static update | open (speculative) | roadmap, PERTURB24K #3 |
| — | Static rank sweep r32–r1024 | **done** on Nemotron 24K ([ABL24K.md](ABL24K.md)); r1024 at 100K not run | ABL24K, MIX100K |
| D6 | Draft length at inference | planned | [D6.md](D6.md) |
| D7 | Training block size | planned | [D7.md](D7.md) |
| M9–M11 | Data scale at fixed updates, updates at 24K, 100K pool | planned in the original matrix; partly covered by MIX100K / NEWMIX | [M9.md](M9.md), [M10.md](M10.md), [M11.md](M11.md) |
| — | Feedback-continuation paths, bank warmup, replay, prefix refresh, lr / dropout sweep | flagged for later | `dflash_port/EXPERIMENT_MATRIX.md` open items |

## 8. Open questions (not experiments)

- Is dynamism additive with static rank? ([future_core_matrix_generator](experiment_suggestions/future_core_matrix_generator.md) §6)
- Would a category-routed static r512 (4 LoRAs, no generator) match everything? (core-matrix doc §6; §5 above)
- Gauge or saddle risk for joint B = 0 training, and the T2L head layout for GQA v_proj (core-matrix doc §6).
- Serving cost of a per-request M at r512, and the latency of high-rank statics (core-matrix doc §6, ABL24K Limits).
- Effects below about 0.02 τ need more seeds or larger eval sets.
- EAGLE-3 side: robustness of the DeepSeek ttt7 generator result ([dflash_port/FINDINGS.md](../../dflash_port/FINDINGS.md) §10).
- Upstream DFlash in vLLM, and RedHat vs z-lab checkpoint configs (FINDINGS §10).

## 9. Source documents

- Plans and critiques (`experiment_suggestions/`):
  - [future_suggestions](experiment_suggestions/future_suggestions.md) (2026-11-10, parts 1–2);
  - [roadmap_2026-11-12](experiment_suggestions/roadmap_2026-11-12.md);
  - [plan_24k_2026-11-13](experiment_suggestions/plan_24k_2026-11-13.md);
  - [collapse_diagnostics_plan_2026-11-16](experiment_suggestions/collapse_diagnostics_plan_2026-11-16.md);
  - [plan_new_directions_2026-11-18](experiment_suggestions/plan_new_directions_2026-11-18.md);
  - [future_core_matrix_generator](experiment_suggestions/future_core_matrix_generator.md);
  - [future_chunked_lora_refresh](experiment_suggestions/future_chunked_lora_refresh.md).
- Reports with next-step sections: [AMB.md](AMB.md), [NEWMIX.md](NEWMIX.md), [GENDIAG.md](GENDIAG.md), [MIX100K.md](MIX100K.md), [ABL24K.md](ABL24K.md), [PERTURB24K.md](PERTURB24K.md), [ANALYSIS24K.md](ANALYSIS24K.md), [MIX24K.md](MIX24K.md).
- Working records:
  - `dflash_port/amb/TODO.md`;
  - `dflash_port/newmix/`;
  - `dflash_port/EXPERIMENT_MATRIX.md`;
  - `notes_to_myself.txt` (the user's own notes).
