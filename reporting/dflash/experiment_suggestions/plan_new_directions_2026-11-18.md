# Plan: new directions after GENDIAG (2026-11-18)

> **Status: agreed directions, not started.** Brainstorm with the user, 2026-11-18. Next concrete step: the new 6-domain
> prompt dataset (`new_training_resources/PROMPT_DATASET_GUIDE.md`, curated in a separate chat). Experiments start after
> it exists. Claims marked [repo] are from our reports; [paper] from the cited paper; the rest is reasoning, not measured.

## 0. User constraints (2026-11-18)

- **The method must use a generator.** The goal: a dynamic generator setup that beats both the base drafter and the static
  LoRA. Static LoRAs are run only as fair comparisons; no generator-free method is a goal.
- The user does not think the architecture is at fault: the EAGLE-3 generator beat its static LoRA. Something may be bugged
  or need adjusting in the DFlash port; check that (§3).
- Small generators with small output heads are a must-try. ΔW = B·M(x)·A is a must-try, with the variants of g in §4.
- Domains must be testable separately and with donors (dynamism, donor LoRAs per domain).
- Greedy vs one temperature value: an extra evaluation on top of the chosen setup, not an axis.
- Chunked LoRA refresh during long generations: future only, after a verified generator win
  (`future_chunked_lora_refresh.md`).

## 1. Diagnosis that motivates the new data

- [repo GENDIAG] On the Nemotron-derived 24K data the generator does not read its prompt: own ≈ same-category swap ≈
  average LoRA, and a no-input twin matches it. ≈ 1% of the per-row gradient is reproducible and row-specific.
- [repo FINDINGS; paper DFlash 2602.06036] Our r0001 / r0002 prompts come from Nemotron Post-Training v2. The z-lab drafter
  was trained on ≈ 800K Nemotron v2 + CodeAlpaca samples with target-regenerated responses. **Every row we evaluated is
  in the drafter's own training distribution.**
- [repo notes/07] The EAGLE-3 generator's math gain was mostly domain routing: correct donor 79.3, fixed donor 77.2,
  cross-category donor 70.1 (acceptance %). Chat looked prompt-specific (60.0 / 54.0 / 55.2), but a same-category random
  donor was never run.
- *Reading:* a generator wins when the drafter is weak on a domain and the domains pull one static LoRA in conflicting
  directions. Neither holds for the z-lab drafter on Nemotron categories. Hence a new dataset with domains the drafter
  was not trained on, and with per-prompt content (schemas, personas, formal statements, captions).

## 2. The new dataset (being curated)

`new_training_resources/PROMPT_DATASET_GUIDE.md`: ≈ 1M English prompts (500K variant), 6 equal domains:
general chat (Magpie, no math/code/role-play), math (NuminaMath-1.5, verifiable), coding (Magicoder-OSS, KodCode, Tulu
personas-code), science (TextbookReasoning), persona role-play (OpenCharacter; system = character profile), formal and
structured (SQL / Lean 4 / TikZ, equal thirds, reported per sub-domain). No Nemotron, no CodeAlpaca lineage. 2K
validation + 2K test per domain (and per formal sub-domain).

Use (user 2026-11-18):
- Training subsets of 10K, 24K, … drawn later, as with Nemotron. Responses (Qwen3-8B, r0001 settings) and stores are made
  later, per subset, not by the curation chat.
- In-distribution evaluations use subsets of the 2K validation sets; the existing OOD evaluation stays as it is.
- Expected roles: role-play and formal/structured are the most out of the drafter's training distribution and carry
  per-prompt content; chat / math / code / science are the closest to its training data and act as in-distribution anchors.

## 3. P0: parity and bug checks (before new arms)

1. Reading controls (same-category swap, average LoRA, z̄) on an EAGLE-3 generator checkpoint, if one is still available.
   Tells whether the EAGLE-3 win was reading or routing.
2. Recipe-parity table EAGLE-3 vs DFlash port: loss, cohort size and grouping, LRs (trunk vs heads), updates, head init,
   conditioning layers, rank, modules, precision.
3. Adjustments to try on existing 24K data with pt256 (cheap):
   - T2L-style init [paper T2L 2506.06105, "Bias-HyperInit"]: head biases = a trained static LoRA, small nonzero head
     weights (ours start at 0, so the trunk gets exactly zero gradient at the start [repo GENDIAG]);
   - lower LR for heads than for the trunk;
   - fp32 master weights with bf16 compute (differs from the pure-fp32 probe already run).

## 4. Generator architectures (small heads; all keep a generator)

We already have T2L's module and depth embeddings (`src/speculators/generator/model.py:87-96`, 32-d each, concatenated
with z). T2L shrinks the head with extra **A/B** and **rank-index** embeddings: one call emits one matrix (M variant) or
one rank row of size d (S variant, 4.9M params total) [paper].

| Arm | Generator output | Head size (approx.) |
|---|---|---|
| H-S (T2L-S) | one rank row per call; embeddings for layer, module, A/B, rank | ≈ 1M (vs 0.23B now) |
| C-full | ΔW = B(I + g)A on a frozen static r512 basis (SVD of the trained static), g full r×r, one head shared by all 20 modules | ≈ 34M at W = 128 |
| C-diag | g = diag(s(x)): per-prompt singular-value scaling (Transformer²-like) | ≈ 66K |
| C-lowrank | g = UVᵀ, k = 4 | ≈ 0.5M |
| C-joint | A, B trained jointly at r128, M = I + g | |
| Mix-K | weights over K static LoRA experts, experts initialized from per-domain static LoRAs | K logits per module |

- **Update 2026-11-21 (user):** the first core arm is **AMB r64**: A, B trained jointly with the generator, M = I + g(x)
  full r×r, heads per module type, r 64 (`dflash_port/amb/`). **Future directions (user 2026-11-21):** the diagonal core
  M = diag(1 + s(x)) (C-diag; meaningful only with SVD-aligned A,B) and the low-rank core M = I + U(x)V(x)ᵀ with k = 4
  (C-lowrank), as ablations after AMB r64.
- Twin for every core arm: same frozen basis with a learned constant M. The generator must beat its twin, not only static.
- Once heads are small, the encoder's first layer (20,481 → 512, ≈ 10.5M) dominates the size; consider a smaller input
  projection.
- Details and parameter tables for the core design: `future_core_matrix_generator.md`.

## 5. Making the generator read (training-side)

- **Swap-margin loss:** hinge on L(own) − L(same-domain swap) + margin; other-domain swap as the easy negative.
- **Condition dropout + guidance:** train with an empty condition with probability p; at inference
  ΔW(∅) + w·(ΔW(x) − ΔW(∅)), w swept. ΔW(∅) is the built-in twin.
- **Reconstruction pretraining (T2L mode):** first regress the generator onto per-domain (per-sub-domain) static LoRAs,
  then fine-tune end to end. Starts from routing instead of collapsing to its twin. [paper] T2L's random-description
  ablation shows reading in that mode (73.3 → 51.4).
- **Centred dynamic part** on top of a frozen static base (GENDIAG centred heads produced reading; combine with a strong
  base and a gate that starts closed).
- **Reading controls as a pass/fail gate** on every arm: own − same-domain swap > 0 (CI excludes 0), own − twin > 0, and a
  win over static at matched parameter count.

## 6. Controls on the new data

- Pooled static LoRA r32 / r128 / r512.
- **Static LoRA per domain (and per formal sub-domain), routed by label**: the routing ceiling. Approaching it = the
  generator routes; beating it = reading below the domain level.
- Twins (constant input) for every generator arm.
- Donor tests: same-domain row, other-domain row, same sub-domain row (formal), per-domain average LoRA.

## 7. Phases after the dataset exists

| Phase | What | Decides |
|---|---|---|
| P0 | parity checks and adjustments (§3); can run on the old 24K data | rules out a bug |
| P1 screen | per domain / sub-domain: base τ, a static LoRA per domain on 1–2K rows, **transfer matrix** (domain i's static scored on domain j) | how much conflict, i.e. room for a generator |
| P2 build | responses + stores for the chosen subset (e.g. 6 × 4K, then 6 × 24K) | |
| P3 arms | controls (§6) + current generator + §4 arms, reading controls throughout | architecture |
| P4 forcing | §5 tricks on the best 1–2 arms; 2 seeds for finalists; one temperature eval | the setup to scale |
| Later | chunked refresh (`future_chunked_lora_refresh.md`); serving tok/s | |

## 8. Parked

- Multilingual language × task grid (literature: acceptance drops outside English [paper 2605.30580]; distilling on one
  task hurts another). The new dataset is English only; revisit if the English domains show no conflict.
- Super-NaturalInstructions: mostly short-output classification tasks; at most its long-output generation tasks later as a
  "many tasks" axis.
