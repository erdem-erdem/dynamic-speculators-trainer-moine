# BACKBONES: which operation makes the better prompt-to-LoRA generator? (plan, 2026-11-26)

> **Status (2026-11-27): done.** All 10 runs trained, evaluated and analysed; report `reporting/dflash/BACKBONES.md`, page
> https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj. Deviations from this spec: §10.
>
> Living files: this `PLAN.md` (design, what to build, in order), `PROGRESS.md` (what happened, with evidence),
> `TODO.md` (open items). Report after the runs: `reporting/dflash/BACKBONES.md`. Visual proposal page: Generator
> Backbone Lab, https://claude.ai/artifact/YTYDiDkrmU57dhbi4roFLh (source `reporting/dflash/pages/backbone_lab.html`).
> Literature behind it: `reporting/dflash/WEIGHTGEN_LIT.md` and the Prompt-to-Weights Atlas.

This document is meant to be enough for an agent to implement, test, train, evaluate and analyse the 10 runs without
other context. Read §1–§3 first, then follow §6 step by step.

---

## 0. Decisions (user, 2026-11-26)

| # | Decision |
|---|---|
| D-1 | Compare **operations**, not variants: attention, diffusion and convolution, three arms each, plus an MLP baseline in the same format. Variants of each arm come later. |
| D-2 | **No narrow bottlenecks.** No 32-d code, no 64-d VAE latents. Every internal width is ≥ 1,024. |
| D-3 | **Generator budget ≈ 400M** per arm (the big generator is 448.8M). Backbone ≈ 300–350M; shared parts ≈ 50M (plus an 8.5M static path, §2.4). |
| D-4 | **Arms that need a target bank (D1 weight-space diffusion, D2 VAE + latent diffusion) are postponed.** How the LoRA bank is generated is not decided. They are recorded in `reporting/dflash/FUTURE_DIRECTIONS.md` §2 (flagged "postponed: target bank"). |
| D-5 | Remaining backbone arms: **M, A1, A2, A3, D3, C1, C2, C3 = 8 runs.** |
| D-6 | Plus **2 runs on the familiar MLP generator** (the NEWMIX big generator r64, unchanged architecture) with one extra loss term that rewards LoRAs that differ between prompts: a **cross-apply contrastive loss**, coefficient **λ = 0.1** and **λ = 0.05**. |
| D-7 | **Total: 10 runs**, all NEWMIX 24K, 3 epochs, same data, schedule, loss and evaluation as the existing NEWMIX 24K arms. The existing 24K runs (static r64, big generator r64, A·M·B r64, full FT) are the reference arms; they are not re-run. |
| D-8 | The analysis protocol on the Backbone Lab page (performance, reading, dynamism, components, loss attribution, mechanism-specific, cost) is accepted as is (§7). |
| D-9 | Phase 2 (rank scaling, r ∈ {32, 64, 128, 256} for static, A·M·B and the winners) comes after this, not now. |

## 1. Setting (what exists today)

- **Drafter**: `z-lab/Qwen3-8B-DFlash-b16` (5 layers, 16-token blocks). **Verifier**: Qwen3-8B. τ = accepted length per
  16-token block including the bonus token; acceptance rate AR = (τ − 1) / 15.
- **Adapted modules**: q, k, v, o in each of the 5 drafter layers = 20 modules. q, o: 4096 → 4096; k, v: 4096 → 1024
  (GQA). One rank unit across all 20 modules = 133,120 numbers; r = 64 → 8,519,680 (= static r64).
- **Condition**: for each training row, the verifier's hidden states at the last prompt token from 5 layers, stored in the
  activation store (`output/dflash-lora/activation-store-newmix24k`), concatenated to 20,480 numbers, plus the prompt
  length. `common.yaml` sets `context.max_examples: 1` (one conditioning row per generated LoRA) and
  `episodes_per_update: 18` (18 prompts, each with its own LoRA, per optimizer update).
- **Current generator** (`src/speculators/generator/model.py`, `LoRAGenerator`): encoder 20,481 → 512 → 128, set pooling
  → condition 32, decoder [z, module emb, layer emb] → 256 + 2 residual blocks, then heads. "Big generator" heads write all
  of A and B (per type, 436M of 448.8M parameters). A·M·B (`parameterization: core`) writes only a 64×64 core.
- **Training step** (`src/speculators/generator/campaign_train.py`, `train_update`, batched path):
  1. `generator_batch` builds one context per episode and calls `generator.forward_cohorts(contexts)` → a dict
     `{module_name: (A[E, r, in], B[E, out, r])}` for E episodes.
  2. `detached_factors` makes leaf copies. For each episode, the drafter runs on that episode's rows with that episode's
     leaves (`runtime.forward(batch, leaves)` → KL loss vs the verifier) and backprops into the leaves.
  3. `backward_factors(generated, leaves)` pushes the leaf gradients into the generator. Then clip, step.
- **Runner**: `scripts/dflash_port/run_arm.py RECIPE --tier T --mode train|eval|test|ood`. Matrices of runs
  (`examples/dflash-lora/matrices/*.yaml`) run in lanes via `scripts/dflash_port/run_matrix.py` / `run_lane.sh`. Outputs go to
  `/workspace/yusuf/runs/dflash/<tier>/<recipe name>/`.
- **Analysis**: `scripts/dflash_port/newmix/analysis.py` (paired bootstrap stratified by domain, 5000 resamples, every arm),
  `scripts/dflash_port/gendiag/controls.py` (reading controls), `scripts/dflash_port/gendiag/internals.py` and
  `src/speculators/generator/diagnostics.py` (GENDIAG: dynamism, effective rank, η², head static/dynamic split, encoder vs
  head update ratios), `scripts/dflash_port/amb/export_compare.py` (comparison page data).
- **Recipe to copy**: `examples/dflash-lora/newmix/generator_pt256_kl_r64_24k.yaml` (big generator, 24K). Data, pool,
  evaluation rows, `optimization.pretraining_updates: 4000` (24,000 × 3 / 18), validation every 250, KL training recipe
  `newmix/training_recipe_kl_r64.yaml`. All 10 runs keep these.

What the earlier runs say (why these runs): richer conditions did not help; the reading side gets small updates and a small
share of the loss reduction; the generators route by domain (domain-mean ΔW costs A·M·B only −0.005 τ at 102K); ΔW
varies across prompts in 2–3 directions; size 66M–2.2B made no difference. Sources: `reporting/dflash/AMB.md`,
`NEWMIX.md`, `GENDIAG.md`, `ABL24K.md`, and the EAGLE-3 results page.

---

## 2. The shared skeleton of the 8 backbone arms

All 8 backbone arms are one new class with a switchable backbone. Only the backbone differs.

```
condition tokens (5 + 1)  ─┐
                           ├─► BACKBONE (≈ 300M, the variable) ─► unembed per module type ─► A rows, B columns
1,280 output tokens       ─┘                                       (+ static path)          → drafter, KL to verifier
```

### 2.1 Condition tokens (input, no flattening)

- Split the stored summary (20,480) into its 5 verifier layers: `s ∈ R^{5×4096}`.
- `c_ℓ = LayerNorm(W_in · s_ℓ) + e_layer_cond[ℓ]` with one shared `W_in: 4096 → d` (d = 1,024): 4.2M. (Option kept
  for later: one projection per layer, 21M.)
- A 6th token for the prompt length: `c_len = W_len · [log1p(length)]` (a 1 → d linear).
- With `max_examples > 1` (not used in these runs) all examples' tokens are concatenated, giving 6 × count tokens. The
  arms below take any number of condition tokens.
- The constant-input twin (`architecture.input_mode: constant`) zeroes s and sets length 1, as today.

### 2.2 Output tokens

- One token per (layer ℓ ∈ 0..4, module type t ∈ {q, k, v, o}, rank index j ∈ 0..63): **T = 1,280 tokens**.
- Initial state: `u_{ℓ,t,j} = e_layer[ℓ] + e_type[t] + e_rank[j]` (three learned tables of width d; factorised position
  embedding). Each arm decides how the condition enters (§3).
- Ordering, used by the sequence arms (C1, attention masks are full anyway): **layer-major, then type, then rank**:
  index = ((ℓ · 4) + t) · 64 + j.

### 2.3 Unembedding (shared by every arm)

- Per module type t, a linear map `U_t: d → in_t + out_t` (q, o: 8,192; k, v: 5,120).
- Token (ℓ, t, j) → `[a ; b] = U_t · LayerNorm(h_{ℓ,t,j})`: `a` (in_t) is row j of `A_{ℓ,t}` (r × in), and `b` (out_t) is column
  j of `B_{ℓ,t}` (out × r).
- Size: 1,024 × (8,192 + 5,120 + 5,120 + 8,192) ≈ 27.3M.
- Implementation: gather tokens by type, one matmul per type, then reshape to `[E, 5, 64, in]` and `[E, 5, 64, out]`, and
  split into the 20 module keys.

### 2.4 Static path and initialisation (start exactly at a static LoRA)

- Each module key k gets a static pair `(A0_k, B0_k)`, initialised like the static LoRA (A0 Kaiming-uniform as
  `nn.init.kaiming_uniform_(a=√5)`, B0 = 0) and stored as float32 masters (as in the core parameterization). That is 8.5M.
- Generated factors: `A_k(x) = A0_k + ΔA_k(x)`, `B_k(x) = B0_k + ΔB_k(x)`, where ΔA, ΔB come from the unembedding.
- **`U_t` weights and biases are zero-initialised**, so ΔA = ΔB = 0 at update 0 and the model equals the static LoRA.
- This is the same idea as the `per_type_bias` hybrid. It makes every arm comparable to static r64 at update 0, and it
  separates the "static part" (A0, B0) from the "dynamic part" (U · backbone) for the loss-attribution analysis.
- Scale: unchanged; the drafter's adapters apply α / r (from the training recipe) to B·A.
- Gradient note: with U = 0, the backbone gets no gradient until U moves (U's gradient is non-zero from step 1, since
  h ≠ 0). This is the same behaviour as the existing zero-initialised heads.

### 2.5 Parameter budget per arm (target)

| Part | Params |
|---|---|
| Condition projection (shared 4096 → 1024, + length, + layer emb) | ≈ 4.2M |
| Output position tables (5 + 4 + 64) × 1,024 | ≈ 0.07M |
| Unembedding U (4 types) | ≈ 27.3M |
| Static path A0, B0 | 8.5M |
| **Backbone** | **≈ 300–350M** (set depth to land here; §3 gives starting depths) |
| Total | **≈ 340–390M** |

Print the exact count at construction (`sum(p.numel())`, per part) and record it in `PROGRESS.md`. If an arm is off by
more than ±10 % from 330M of backbone, adjust the depth, not the width.

### 2.6 Interface the new class must provide

The training, evaluation, serving and analysis code calls the generator through a small interface. The new class must
match it:

| Member | Used by | Contract |
|---|---|---|
| `__init__(input_dim, shapes, rank, architecture, max_examples, *, feedback_dim=0, layout=None, head_sharing=...)` | `study.py:403`, `engine.py:220`, `feedback_training.py:67`, `serving/bundle.py:63` | Same signature. `feedback_dim` must be 0 (raise otherwise). `head_sharing` is ignored (log it). |
| `forward(summaries, lengths, feedback=None)` | serial path | One context → dict of `(A[r,in], B[out,r])` (no leading dim). |
| `forward_cohorts(contexts, feedback=None)` | `campaign_train.generator_batch`, `offline_eval`, `diagnostics` | List of E contexts → dict of `(A[E,r,in], B[E,out,r])`. Never pool across cohorts. |
| `shapes`, `rank`, `max_examples`, `layout` | controls, offline eval | As in `LoRAGenerator`. |
| `prompt_free_factors()` | reading controls (`bias_only`) | Return the static path `{k: (A0_k, B0_k)}`. |
| `constant_input` | twin | Honour `architecture.input_mode`. |
| `_apply` override | dtype moves | Keep A0, B0 float32 when the module is cast to bf16 (copy `LoRAGenerator._apply`). |
| `state_dict` round trip | checkpoints, `run_arm --mode eval` | Plain `nn.Module` state. |

GENDIAG `diagnostics.py` reads `gen.encoder`, `gen.condition`, `gen.decoder`, `gen.heads`, `gen.biases` (lines 286–314). For
the new class, add a `diagnostic_groups()` method that returns named parameter groups (`reader` = condition projection
plus any condition-specific blocks, `backbone`, `unembed`, `static`), and make `diagnostics.py` use it when present
(`hasattr(gen, "diagnostic_groups")`), keeping the old path for `LoRAGenerator`. Controls variants that need the old
decoder (`zbar`, `dbar`) are skipped for the new class; every factor-level and dense variant still runs (§7.2).

---

## 3. The 8 backbone arms

Common to all: d = 1,024, pre-norm (LayerNorm), GELU, dropout 0, bf16 compute with float32 static masters (as the
existing generator), and the §2 input/output. "Block" counts are starting points for ≈ 300–330M of backbone.

### M: MLP over tokens (baseline in the new format)

- Per output token: `x = [concat(c_1..c_6) ; u_{ℓ,t,j}]` (6 × 1,024 + 1,024 = 7,168) → Linear 7,168 → 2,048 (14.7M).
- **36 residual MLP blocks**: `x ← x + W2 · GELU(W1 · LN(x))`, W1, W2: 2,048 × 2,048 (8.4M per block, ≈ 302M).
- LN, Linear 2,048 → 1,024, then unembed.
- Tokens never interact. All 1,280 tokens go through the same weights (batched as `[E·T, ·]`).
- Purpose: separates "MLP is weak" from "the old MLP had a 32-d code and 436M of heads".

### A1: self-attention over [condition tokens + output tokens]

- Sequence = `[c_1..c_6 ; u_1..u_1280]`, length 1,286.
- **24 pre-norm transformer blocks**, d 1,024, 16 heads, MLP 4d (12.6M per block, ≈ 302M). Full bidirectional attention.
  Use `torch.nn.functional.scaled_dot_product_attention` (flash).
- Read out positions 6..1,285 → unembed.
- Question: does joint attention, where tokens read the condition *and* coordinate with each other, beat independent
  MLP generation?

### A2: cross-attention decoder

- Output tokens only (1,280) in the residual stream. Condition tokens are kept separate and normalised once.
- **20 blocks**: self-attention (output ↔ output), then cross-attention (queries = output tokens, keys and values = the 6
  condition tokens), then MLP 4d (≈ 16.8M per block, ≈ 336M).
- Question: does a dedicated read path give the reader a stronger gradient than the shared stack of A1? Compare A2 with
  A1; also look at reader update ratios (§7.5).

### A3: cross-attention only (no token–token attention)

- As A2 without the self-attention sub-layer: **24 blocks** of cross-attention to the condition, then MLP 4d (≈ 12.6M per
  block, ≈ 302M).
- Question: A3 vs M measures what attention-based *reading* adds; A2 vs A3 measures what *token coordination* adds.

### D3: denoising generator trained end to end (the only diffusion arm now)

- Start state: `x⁰_{ℓ,t,j} = u_{ℓ,t,j} + σ · ε`, ε ~ N(0, I) of width d, σ = 1.0.
- **K = 4 refinement steps** with one shared network: the A1 transformer (24 blocks, same size, ≈ 302M) plus adaLN
  conditioning on a learned step embedding `e_step[k]` (adaLN-Zero as in DiT: per block, a Linear d → 6d producing
  shift, scale and gate, zero-initialised; ≈ 6.3M per block, so use **20 blocks** to stay ≈ 330M).
- Step k: run the network on `[c ; xᵏ]` → `xᵏ⁺¹ = xᵏ + f(xᵏ, c, k)` (residual update of the output-token states). After
  step K → unembed.
- Loss: only the usual KL on the final LoRA, backpropagated through all K steps. No target bank, no noise-prediction loss.
- Noise in evaluation: one fixed noise sample per row, seeded by the row id (`torch.Generator().manual_seed(hash(row_id))`),
  so evaluation is deterministic. The mechanism analysis (§7.6) also measures the spread over 3 seeds.
- Compute: ≈ K × A1's generator forward. If an update is more than 2.5× slower than A1's, use K = 2 and record it.
- Question: D3 vs A1 (the same network applied once) asks whether iterative refinement itself helps.

### C1: 1D convolution over the output-token sequence

- Output tokens in layer-major order (§2.2) as a 1D signal `[E, d, 1280]`.
- Condition: `g = mean(c_1..c_6)` → per block, FiLM `(γ, β) = W_film · g` (d → 2d, zero-initialised so γ = 1, β = 0 at
  start).
- **22 blocks**: `x ← x + MLP(FiLM(LN(Conv1d(x, k=3, dense 1,024 → 1,024, padding 1))))`, MLP 4d. Per block: conv 3.1M + MLP
  8.4M + FiLM 2.1M ≈ 13.6M (≈ 300M).
- Question: C1 vs A1 is the cleanest attention-vs-convolution comparison. Does a locality prior (neighbouring ranks and
  modules) beat global attention?

### C2: 2D convolution over the (module-layer × rank) grid

- Output tokens as a 2D map `[E, d, 20, 64]` (rows = 20 (layer, type) pairs in layer-major order; columns = rank).
- Same FiLM conditioning as C1.
- **15 blocks**: `x ← x + MLP(FiLM(LN(Conv2d(x, 3×3, dense 1,024 → 1,024, padding 1))))`, MLP 4d. Per block: conv 9.4M +
  MLP 8.4M + FiLM 2.1M ≈ 19.9M (≈ 300M). Full resolution, no stride or pooling.
- Question: C2 vs C1 asks whether the structure is 2D (across ranks and across modules/layers at once).

### C3: hyper-convolutional decoder (DnD, adapted)

- Input: the condition as an image. `s ∈ R^{5×4096}` reshaped to `[E, 5, 64, 64]` (5 channels = 5 verifier layers; 64 × 64
  = the 4,096 hidden units), plus the length broadcast as a 6th channel.
- **Hyper-convolution blocks** (DnD Eq. 5): per block, `ConvW` (1 × 3 conv along width), `ConvH` (3 × 1 along height) and
  `ConvL` (1 × 1 channel mixing); `x ← ConvL((ConvH(ConvW(x)) + ConvW(ConvH(x)) + b) / 3)` with a residual connection when
  the channel count is unchanged, GroupNorm, GELU. Channel schedule 6 → 128 → 256 → 512 → 1,024, then 1,024-channel
  blocks until the backbone is ≈ 300M (about 30 blocks at 1,024; count it).
- Spatial size stays 64 × 64. At the end, `AdaptiveAvgPool2d((20, 64))` maps rows to the 20 (layer, type) pairs. Columns
  are the 64 rank directions. Add the output position embedding `u` to the pooled map. This gives the `[E, 1,024, 20, 64]`
  output-token states → unembed.
- Differences from DnD: our KL loss replaces its MSE to checkpoints; one prompt (not a prompt batch) per LoRA.
- Question: does convolving the condition's own structure (layer channel × hidden grid) beat the flatten-and-project
  input of every other arm?

### 3.1 Postponed (need a target bank, D-4)

- **D1** weight-space diffusion (DiT on the 1,280 weight tokens, DDPM, x₀-prediction, DDIM sampling) and **D2** wide VAE
  (latent ≥ 1,024 per token) + latent DiT. Both learn from a bank of per-prompt LoRAs. The user has not decided how the bank
  is generated (candidates: the big generator's outputs, per-cluster fine-tunes, per-prompt test-time training). Recorded
  in `reporting/dflash/FUTURE_DIRECTIONS.md`.

---

## 4. The 2 contrastive runs on the familiar MLP generator

### 4.1 What stays the same

Exactly `examples/dflash-lora/newmix/generator_pt256_kl_r64_24k.yaml` (big generator r64, 448.8M, per-type heads,
decoder 256, condition 32, KL, 4,000 updates, 18 episodes per update). The reference run already exists:
`newmix24k-generator-attn-r64-3ep-kl-pt256`. Only the loss changes.

### 4.2 The loss: cross-apply hinge (chosen)

In each update the 18 episodes are 18 different prompts `x_i`, each with its own generated LoRA `θ_i = G(x_i)` and its own
rows `R_i`. The usual loss is the KL of the drafter with `θ_i` on `R_i`: `L_own(i) = L(R_i ; θ_i)`.

**Cross-apply**: also evaluate prompt i's rows with another prompt's LoRA, `L_cross(i) = L(R_i ; θ_{π(i)})`, where π is a
partner drawn uniformly from the other episodes of the update (π(i) ≠ i, seeded; **changed 2026-11-26 from a derangement, §10 I-1**). The loss rewards the own LoRA
for being better on its own rows than another prompt's LoRA, by at least a margin:

```
gap(i)     = L_cross(i) − L_own(i)                       (> 0 means the own LoRA is more specific)
m(i)       = μ · stopgrad(L_own(i))                      (relative margin, μ = 0.05)
L_contr    = mean_i  relu( m(i) − gap(i) )               (hinge: zero once the gap reaches the margin)
L_total    = L_KL + λ · L_contr,   λ ∈ {0.1, 0.05}       (the two runs)
```

Gradients flow into both `θ_i` (lower `L_own`) and `θ_{π(i)}` (raise `L_cross`), through the generator. That is what pushes
LoRAs of different prompts apart.

**Why this formulation (alternatives considered):**

| Option | Verdict |
|---|---|
| **Cross-apply hinge, one derangement negative, relative margin (chosen)** | Works in function space: it measures the drafter's actual loss, which is what τ depends on. It is bounded, because the hinge stops pushing once the own LoRA is μ = 5 % better than a foreign one, so it cannot drive LoRAs to be bad for everyone. Cost ≈ one extra drafter forward/backward per episode on one microbatch (§4.3). Logs a directly interpretable metric (the gap). |
| Full InfoNCE over all 18 × 18 cross-applications | The strongest signal, but 18× the drafter forwards. Too slow at the drafter's size. |
| InfoNCE over a few negatives (k = 3) | 3× the extra cost of the chosen option. Softmax scores over KL values need a temperature that is hard to set across domains. A later variant if the hinge shows a gap but no τ gain. |
| Weight-space variance or covariance floor (VICReg on generated ΔW) or cosine diversity of LoRAs | Cheap, but it rewards *any* difference, including directions the drafter does not care about. Weight differences do not imply function differences (T2L Appendix D). Kept as a later variant (S3 in the survey). |
| Stop-gradient on the negative | Removes the push-apart term, so it no longer creates variance. Rejected. |

**Negatives**: a uniform partner mixes same-domain and cross-domain pairs. With 18 prompts drawn uniformly from 6
balanced domains (≈ 3 per domain), a prompt has ≈ 2 same-domain partners among the other 17, so ≈ 12 % of pairs are
same-domain; the exact share depends on how the episode sampler draws prompts (check and log it). Cross-domain pairs are easy, since the generator already routes by domain. Same-domain pairs are what force
finer reading. Log the gap separately for same-domain and cross-domain pairs. A later variant samples same-domain negatives
only, which needs an episode sampler that groups domains.

### 4.3 Implementation in `train_update` (batched path)

1. Config: `Optimization.contrastive_weight: float = 0` (λ), `Optimization.contrastive_margin: float = 0.05` (μ),
   `Optimization.contrastive_microbatches: int = 1`. Omit them from the config dump at their defaults, so earlier run
   identities are unchanged (follow `Architecture._omit_default_input_mode`).
2. After the own pass for episode i, if λ > 0: take the first `contrastive_microbatches` microbatch(es) of `R_i` (the same
   batches as the own pass, to keep the pair matched), and run `runtime.forward(batch, leaves_cross)` with
   `leaves_cross = {name: (A[π(i)], B[π(i)])}` taken from `leaves_batch` (the detached leaves, so the gradient reaches the
   generator through `backward_factors` as usual).
3. Compute `L_own_mb(i)`, the own loss on the *same* microbatch(es), as a second forward (or keep the own pass's
   per-microbatch loss tensor, if it can be kept without holding the graph twice; the simple version recomputes it).
   Then `gap = L_cross_mb − L_own_mb`, `term = relu(μ · L_own_mb.detach() − gap)`, and backprop
   `λ · term / E` into the leaves.
4. Because the leaves of episode π(i) receive gradient from episode i's rows, `backward_factors(generated_batch,
   leaves_batch)` already routes everything correctly. No change there.
5. Log per update: `train/contrastive_loss`, `train/contrastive_gap` (mean), `train/contrastive_gap_same`,
   `train/contrastive_gap_cross`, `train/contrastive_active_frac` (share of episodes with term > 0).
6. Cost: about 2 extra drafter forwards and 1–2 backwards per episode on one microbatch. Expect +30–60 % time per update;
   measure it in the smoke run.

The contrastive term is implemented generically, so it also works with the new backbone class (for later runs). In these
10 runs it is used only with the MLP generator.

---

## 5. Run list (10 runs, NEWMIX 24K, 3 epochs)

| # | Run name (recipe `name`) | Generator | Loss | Backbone params (target) | Compared with |
|---|---|---|---|---|---|
| 1 | `newmix24k-bb-mlp-r64-3ep-kl` | M | KL | ≈ 315M | big generator (existing), static r64 |
| 2 | `newmix24k-bb-attn-self-r64-3ep-kl` | A1 | KL | ≈ 302M | M |
| 3 | `newmix24k-bb-attn-cross-r64-3ep-kl` | A2 | KL | ≈ 336M | A1 |
| 4 | `newmix24k-bb-attn-crossonly-r64-3ep-kl` | A3 | KL | ≈ 302M | A2, M |
| 5 | `newmix24k-bb-denoise-k4-r64-3ep-kl` | D3 | KL | ≈ 330M | A1 |
| 6 | `newmix24k-bb-conv1d-r64-3ep-kl` | C1 | KL | ≈ 300M | A1 |
| 7 | `newmix24k-bb-conv2d-r64-3ep-kl` | C2 | KL | ≈ 300M | C1 |
| 8 | `newmix24k-bb-hyperconv-r64-3ep-kl` | C3 | KL | ≈ 300M | M |
| 9 | `newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p1` | big generator (unchanged) | KL + 0.1 · L_contr | 448.8M total | big generator (existing) |
| 10 | `newmix24k-generator-attn-r64-3ep-kl-pt256-contr0p05` | big generator (unchanged) | KL + 0.05 · L_contr | 448.8M total | big generator, run 9 |

Reference arms (existing, not re-run): static r64, big generator r64, A·M·B r64, full FT, all NEWMIX 24K
(`reporting/dflash/AMB.md`).

Each run gets a recipe in `examples/dflash-lora/backbones/` (extends `../common.yaml`, copies the data, pool and eval rows
of `newmix/generator_pt256_kl_r64_24k.yaml`, sets `architecture.backbone: …` or `optimization.contrastive_weight: …`), a
matrix `examples/dflash-lora/matrices/backbones24k_<arm>.yaml` with train, eval, test and OOD v4 entries (copy
`newmix24k_amb_r64.yaml`), W&B prefix `dflash-`, and HF repo `erdem-erdem/dyn-spec-dflash-<name>` (private until the user
decides).

Learning rate: all runs use the existing recipe's lr (1e-4, AdamW, wd 0.01, clip 0.85). Transformers this deep can be
unstable at 1e-4. In the smoke run (§6 step 7), if the loss diverges or the gradient norm stays pinned at the clip for the
first 200 updates, use 5e-5 for that arm with 200 warmup updates, and record it. Do not tune further: one lr per arm,
chosen on the smoke run only.

---

## 6. Implementation, in order

Commit after each step that passes its tests (`git -c user.name=erdem-erdem -c user.email=yusuf.erd.erdem@gmail.com
commit`, message ending with the Co-Authored-By line). Keep `PROGRESS.md` and `TODO.md` current.

1. **Config** (`src/speculators/generator/config.py`, `Architecture`):
   - `backbone: Literal["legacy", "mlp", "attn_self", "attn_cross", "attn_crossonly", "denoise", "conv1d", "conv2d",
     "hyperconv"] = "legacy"`. "legacy" means `LoRAGenerator`, omitted from the dump.
   - `width: int = 1024`, `depth: int | None = None` (None = the arm's default from §3), `heads: int = 16`,
     `denoise_steps: int = 4`, `denoise_sigma: float = 1.0`.
   - All omitted from the dump when `backbone == "legacy"`.
   - Validation: the new backbones require `parameterization: factors`, no head centring, `feedback` off.
2. **Model** (`src/speculators/generator/backbones.py`, new):
   - `TokenLoRAGenerator(nn.Module)` with the §2 skeleton and the §2.6 interface.
   - Backbone modules `MLPBackbone`, `SelfAttnBackbone`, `CrossAttnBackbone(self_attn: bool)`, `DenoiseBackbone`,
     `Conv1dBackbone`, `Conv2dBackbone`, `HyperConvBackbone`, each `forward(cond_tokens [E,C,d], out_tokens [E,T,d]) →
     [E,T,d]`. HyperConv also takes the raw summary.
   - `build_generator(...)`: returns `LoRAGenerator` when `backbone == "legacy"`, else `TokenLoRAGenerator`.
3. **Wire the factory** into the four construction sites (`study.py:403`, `engine.py:220`, `feedback_training.py:67`,
   `serving/bundle.py:63`). The serving bundle may refuse new backbones with a clear error (serving is out of scope).
4. **Diagnostics**: `diagnostic_groups()` and the `diagnostics.py` branch (§2.6). `controls.py` skips `zbar` and `dbar` when
   the generator has no `decoder` attribute, and logs that.
5. **Contrastive loss**: §4.3 in `campaign_train.train_update` (batched path; raise a clear error on the serial path if
   λ > 0), with config fields and logging.
6. **Unit tests** (`tests/unit/generator/test_backbones.py`, `test_contrastive.py`; CPU, tiny sizes, e.g. d = 32, depth 2,
   shapes for 2 layers × 4 types, r = 4):
   - every backbone: output dict keys, shapes and dtypes equal `LoRAGenerator`'s for the same `shapes` and `rank`;
   - identity at init: generated factors equal (A0, B0) exactly, so B0 = 0 gives ΔW = 0;
   - `forward_cohorts` with E contexts equals E calls of `forward` (no cross-cohort leakage), for every backbone,
     including D3 with fixed noise seeds;
   - gradients reach U, the backbone (after U ≠ 0) and the condition projection;
   - A0 and B0 stay float32 after `.to(torch.bfloat16)`; `state_dict` round trip;
   - parameter-count helper per part, and the default depths give 300–350M of backbone at d = 1,024 (count only; do not
     allocate on CPU for this check: compute it analytically or on the meta device);
   - legacy path unchanged: a `LoRAGenerator` config dump and output are identical to before (run identity unchanged);
   - contrastive: λ = 0 gives exactly the old loss and gradients; with a toy drafter, the hinge is zero when the gap ≥ the
     margin; the gradient reaches both θ_i and θ_π(i); the partner choice has no fixed points and is reproducible per seed (§10 I-1).
   - Run the existing generator test suite too (`pytest tests/unit/generator -q`).
7. **Smoke** (GPU, only when GPUs are free; do not touch the user's vLLM processes): for each of the 8 backbones and the
   contrastive generator, a 40-update training on the 24K store with tiny validation (copy
   `newmix/smoke_amb_r64_24k.yaml`). Record peak memory, seconds per update, the parameter count per part, the loss curve
   (finite, decreasing) and the update-0 identity (validation τ at update 0 equals static at update 0). Then reload the
   checkpoint and run `run_arm.py --mode eval` on it, and run `controls.py` on the smoke checkpoint for one backbone arm.
   Pick the lr per §5.
8. **Recipes and matrices** (§5). `--dry-run` every matrix entry.
9. **Docs**: `PROGRESS.md`, `TODO.md`, an `EXPERIMENT_MATRIX.md` row, and a pointer in `dflash_port/PROGRESS.md`. Commit.
10. **Stop and ask the user** before the 10 trainings.

## 7. Evaluation and analysis (the accepted protocol)

Run all of these for each of the 10 runs. The reference arms already have them. Put outputs under
`output/dflash-lora/backbones/` (one folder per analysis). The report `reporting/dflash/BACKBONES.md` follows the
structure of `AMB.md`.

### 7.1 Performance

- `run_arm.py` modes `eval` (validation rows), `test` and `ood` (OOD v4) via each run's matrix.
- Add the 10 runs to `scripts/dflash_port/newmix/analysis.py` (its arm list and run-name map) and run
  `--resamples 5000`. This gives τ, AR, full-block acceptance, per domain and macro over the 6 domains, test and OOD, and
  paired bootstrap Δτ with 95 % CI (stratified by domain) for every pair.
- Required pairs: every arm vs static r64, vs the big generator r64, and vs A·M·B; plus the comparisons in the §5 "Compared
  with" column (M vs big generator, A1 vs M, A2 vs A1, A3 vs A2 and vs M, D3 vs A1, C1 vs A1, C2 vs C1, C3 vs M, contrastive
  runs vs big generator and vs each other).
- Training curves: validation τ every 250 updates (already logged), same plots as NEWMIX.

### 7.2 Reading (does the LoRA depend on the prompt beyond its domain?)

- `scripts/dflash_port/gendiag/controls.py RECIPE --tier newmix24k --split val --per-category 100 --out
  output/dflash-lora/backbones/controls/controls_<arm>.json` (600 validation rows).
- Variants for every arm: `own`, `base`, `swap_same`, `swap_cross`, `mean`, `centroid`, `coef_c`, `pca_k`, `bias_only` (=
  the static path via `prompt_free_factors`). `zbar` and `dbar` only for the legacy generator.
- Pass/fail reading gate, as in AMB: own > swap_same (significant), own > centroid (beats the domain-mean ΔW), and own >
  static r64.
- No twin runs in this batch. The `mean` and `centroid` variants stand in; twins are a follow-up if an arm passes the gate.

### 7.3 Dynamism

From the generated ΔW of the 600 validation rows (use `internals.py` / `diagnostics.py` collection, or a small script
`scripts/dflash_port/backbones/dynamism.py` that calls `forward_cohorts` and forms ΔW_k = B_k A_k per row):

- ρ per projection: ‖ΔW_k(x) − mean_x ΔW_k‖ / ‖mean_x ΔW_k‖, averaged over rows, per module type and layer;
- effective rank (entropy of normalised singular values, and the count of singular values reaching 90 % energy) of the
  matrix of flattened per-row ΔW (centred), pooled and per module;
- η²: the between-domain share of ΔW variance (domain routing ≈ high η²);
- the PCA spectrum (also in the controls output).

The question is whether any arm moves beyond 2–3 directions and below the old η² of about 0.78.

### 7.4 Components

- Per module (q/k/v/o) and layer: ‖ΔW‖ mean, across-prompt variance, and the dynamic share (variance / ‖mean‖²).
- Knockouts: replace one module type's generated ΔW by its mean (or by the static path) and measure Δτ on the 600 rows.
  Use `scripts/dflash_port/analysis/knockouts.py` as a model.

### 7.5 Loss attribution and reading-side starvation

- With the GENDIAG hooks (`runtime.gendiag`, `diagnostics.py`) enabled at the default snapshot interval: per parameter
  group (`reader`, `backbone`, `unembed`, `static`; legacy: encoder, condition, decoder, heads, biases), log the update
  size ‖Δθ‖/‖θ‖ and the gradient norm. Report the ratio reader / unembed: below 1 means the reader moves slower.
- Static vs dynamic share of the loss reduction: evaluate on the 600 validation rows (a) static path only
  (`bias_only`), (b) the full generator. The static share = (base − static path) / (base − full); the dynamic share is the
  rest. For the legacy generator the existing "reading / writing / static" split applies.

### 7.6 Mechanism-specific

- **A1–A3**: attention maps from output tokens to the 6 condition tokens (which verifier layer each module type reads),
  and for A1/A2 the attention between output tokens grouped by (layer, type) (block structure means coordination).
  Average over 100 validation rows per domain.
- **D3**: LoRA spread over 3 noise seeds for the same prompt (‖ΔW_seed − ΔW_seed'‖ / ‖ΔW‖) vs spread across prompts; τ
  for seeds 0–2 on the 600 rows; τ when evaluating with K = 1, 2, 4 steps (no retraining).
- **C1, C2**: FiLM γ/β spread across prompts per block (the prompt-dependent part), and singular-value spectra of the conv
  kernels. **C3**: activation norms per stage, and which input channels (verifier layers) matter, by zeroing one channel
  at a time (Δτ on 100 rows).
- **M**: per-token output variance across prompts, the counterpart of the attention arms' coordination.
- **Contrastive runs**: the logged gap curves (same vs cross domain), the active fraction, and whether `swap_same` drops
  further below `own` than in the reference big generator.

### 7.7 Cost

Parameters per part, training seconds, seconds per update, peak memory, and generation milliseconds per prompt
(`offline_eval` already times `forward_cohorts`).

### 7.8 Reading the results

- An operation wins if its test Δτ vs the big generator is significant and positive *and* it passes or improves on the
  reading gate (§7.2), or clearly raises dynamism (§7.3). τ alone is not enough: a higher τ from a better static part is
  not a better generator.
- A null result is informative: if every operation lands within noise of the big generator and still routes by domain, the
  limit is the objective or the task, not the operation. That points to the contrastive runs and the survey's
  anti-collapse ideas.
- One seed per arm; differences of ≈ 0.02 τ are within seed noise (NEWMIX experience). Re-run the top 2 with a second seed
  before claiming a winner.

## 8. Compute plan

- 10 runs × (train + eval + test + OOD). NEWMIX 24K timing: the big generator trained in ≈ 2.1 h on a shared H100. The
  new backbones process 1,280 tokens through ≈ 300M parameters per prompt, 18 prompts per update. Expect 3–5 h each, D3 up
  to ≈ 2× A1. Contrastive runs: +30–60 %.
- Estimate: ≈ 35–50 GPU-h of training plus ≈ 10 h of evaluation and analysis. Two lanes (two GPUs), only when the user's
  vLLM processes are not using them.
- Order: smoke all → runs 1, 2, 9, 10 first (MLP baseline, attention baseline, contrastive pair) → 3, 4, 6, 7 → 5, 8.

## 9. Out of scope now

D1/D2 (target bank), variants of each arm, twins, 102K runs, rank scaling (phase 2), the survey's other anti-collapse
ideas (MIP input normalisation, VICReg floor, canonical SVD output, least-squares readout, per-block cores), serving.

## 10. Implementation decisions and deviations (2026-11-26, during implementation)

Where the spec above was wrong, ambiguous or silent, this is what was built and why. Code:
`src/speculators/generator/backbones.py`, `config.py` (`Architecture.backbone` …, `Optimization.contrastive_*`),
`campaign_train.py` (`Contrastive`, `contrastive_partners`).

| # | Topic | Decision | Reason |
|---|---|---|---|
| I-1 | Contrastive partner | **User change (2026-11-26):** the partner of episode i is drawn **uniformly from the other E − 1 episodes** of the update (never i itself), seeded by `seed + update · 100003 + 7919`. Not a derangement: two episodes may share a partner. Replaces the derangement in §4.2. | User instruction. |
| I-2 | D3 depth | **17 blocks** (321M backbone), not 20. | §3 arithmetic: 12.6M + 6.3M adaLN = 18.9M per block, so 20 blocks = 378M, above the ±10 % band of §2.5. §2.5 rule: adjust depth, not width. |
| I-3 | C3 depth | **41** hyper-conv blocks at 1,024 channels (7d² ≈ 7.3M each) + ramp d/8 → d/4 → d/2 → d (= 6 → 128 → 256 → 512 → 1,024 at d = 1,024): 301M + 2.8M. | "Count it" in §3. The ramp is written relative to d so tiny test models stay tiny; identical at d = 1,024. |
| I-4 | Budget check | All 8 arms: the whole backbone module (including its reader slices) is within 330M ± 10 %: M 319.1M, A1 302.4M, A2 336.2M, A3 302.4M, D3 321.3M, C1 304.4M, C2 303.3M, C3 303.9M (meta-device count, `test_default_depths_land_in_the_plan_budget`). | §2.5. |
| I-5 | D3 evaluation noise | One fixed noise sample per row, seeded by a CRC32 of the row's conditioning tensors (summary + length) plus `backbone.noise_seed` (default 0), instead of `hash(row_id)`. | The generator interface (`forward_cohorts(contexts)`) has no row id; the content key identifies the row identically, is independent of batching and order (tested), and Python's `hash` is salted per process. `noise_seed` = 1, 2 gives the extra seeds of §7.6; `backbone.eval_steps` gives K = 1, 2 without retraining. Training draws noise from the global RNG (checkpointed). |
| I-6 | Several examples (`max_examples > 1`, unused in these runs) | A1, A2, A3, D3, C1, C2 take all 6·n condition tokens. **M** averages each of its 6 slots over the examples (its concat input has a fixed width); **C3** averages the examples' images. Contexts with different example counts are run in groups of equal count (cohorts never interact). | Fixed-width inputs. Tested (`test_several_examples_per_context`). |
| I-7 | Factor dtype | Generated factors are **float32** (static float32 masters + bf16 delta), as in the AMB core generator, not the generator dtype. | The static path must stay a float32 master (§2.4); every consumer already accepts float32 (core generator). |
| I-8 | Extra config fields | `Architecture.condition_layers` (default 5: verifier layers in the summary) and `Architecture.checkpointing` (default false: recompute backbone blocks in backward; changes no number, tested). Both dumped only for non-legacy backbones. | Tiny test drafters have other summary widths; checkpointing is the memory fallback if an arm does not fit. |
| I-9 | Reader group (`diagnostic_groups`) | `reader` = condition projection, its LayerNorm, condition-layer and length embeddings, plus: M's condition half of the input linear (`cond_in`), A2/A3's condition LayerNorm and cross-attention K/V projections, C1/C2's FiLM linears, C3's channel ramp (C3 has no condition projection: it reads the raw summary). `backbone` = the rest of the backbone and the position tables; `unembed` = U and its LayerNorm; `static` = A0, B0. | §2.6 ("plus any condition-specific blocks"). M's input linear on the concat is split into `cond_in` (no bias) + `tok_in`, which is the same linear map. |
| I-10 | Contrastive pass | The first `contrastive_microbatches` microbatches of episode i are kept from the own pass (same rows, same training noise); `L_own_mb` and `L_cross_mb` are both recomputed on them with **one RNG seed** (same random anchors). The backward is skipped when the hinge is 0 (zero gradient anyway). Timings `train/contrastive_{forward,backward}_seconds` and all `train/contrastive_*` keys appear only when λ > 0, so λ = 0 runs log exactly the old keys. Extra logged key: `train/contrastive_same_share` (share of same-domain pairs in the update). | §4.3 options; matched pairs; λ = 0 byte-identical (tested). |
| I-11 | GENDIAG for token generators | Groups from `diagnostic_groups()`; the per-context condition-token gradient replaces the z gradient (`zgrad`, absent for C3); the probe records spread statistics of summary, condition tokens, backbone output, A, B, the static-vs-delta split (`deltaA`, `deltaB`) and the ΔW geometry. | §2.6. |
| I-12 | Serving | `serving/bundle.load_generator` refuses token backbones with a clear error. | §6 step 3 (serving out of scope). |
| I-13 | HF visibility | The queue pushes **private** repos (`run_lane.sh` takes `VISIBILITY`, default public as before). | §5 ("private until the user decides"). |
| I-14 | **Readout multiplier (all 8 backbone arms)** | `architecture.unembed_multiplier: 0.03125` (= 1/√d): ΔA, ΔB = (1/32) · U(LN(h)). lr stays 1e-4 (recipe), warmup 100. **The §5 lr rule was applied and did not work**, so this replaces it for the backbone arms. Evidence (smoke round 1, `/workspace/yusuf/runs/backbones/smoke/v1/`): with multiplier 1 every arm (M, A1, A2, A3, C1, C2, C3) had the gradient clipped on 95–97 % of updates, gradient norms rising to 10²–10³, and validation τ falling from 5.987 to 1.1–5.9 within 40 updates, already during warmup (lr ≈ 5e-6 at update 5). M probe, 200 updates: lr 5e-5 + 200 warmup (the §5 fallback) still clipped on 99 % of updates, τ 5.987 → 5.847 at update 100; multiplier 1/32 at lr 1e-4: 6 % clipped, grad norm 0.3–0.8 (as the legacy generator), τ 5.987 → 6.100 → 6.106. | Cause: Adam moves every weight of the zero-initialised U by ≈ lr per step, the LayerNormed state has norm ≈ √d = 32 and all 1,280 tokens move coherently, so ΔA/ΔB grow ~d × lr per step, far faster than a static LoRA (or the legacy heads on a 256-wide, un-normalised decoder). Scaling the readout by 1/√d (muP-style) restores a static-LoRA-like step. Field default 1.0, dumped only for token backbones; identity at init unchanged (U = 0). |
| I-15 | D3 memory | `architecture.checkpointing: true` for D3 (K = 4 steps × 17 blocks OOMs at 80 GB without it, smoke round 1). Other arms fit without it (peak 26–55 GiB). | I-8 fallback. |

## 11. How to launch and analyse

**Launch (only on the user's go).** Both GPUs, two lanes in the §8 order, each matrix = train → eval → test → OOD v4,
W&B on (`dflash-` prefix), trained runs pushed to HF as private repos, waits for free GPUs:

```bash
mkdir -p /workspace/yusuf/runs/backbones
nohup scripts/dflash_port/backbones/queue_24k.sh > /workspace/yusuf/runs/backbones/queue.log 2>&1 &
```

Lanes: GPU 0 `mlp → contr0p1 → attn_cross → conv1d → denoise`, GPU 1 `attn_self → contr0p05 → attn_crossonly → conv2d
→ hyperconv`. Logs: `/workspace/yusuf/runs/backbones/{queue,lane0,lane1}.log`, per-matrix `push_*.log`; run dirs
`/workspace/yusuf/runs/dflash/newmix24k/<name>/`. Rerunning the queue resumes (completed entries are skipped). Expected:
≈ 21 h per lane of training plus evaluation (PROGRESS).

**Analyse (after training).**

1. Performance (§7.1): `python scripts/dflash_port/newmix/analysis.py --resamples 5000` (the 10 arms and the required pairs
   are in `BACKBONES` / `BACKBONE_PAIRS`; missing runs are listed and skipped).
2. Reading, dynamism, mechanism (§7.2, §7.3, §7.6), one GPU each, waits for completed training:
   `nohup scripts/dflash_port/backbones/analysis_queue.sh 0 mlp attn_self attn_cross attn_crossonly denoise > /workspace/yusuf/runs/backbones/analysis_0.log 2>&1 &`
   and `... analysis_queue.sh 1 conv1d conv2d hyperconv contr0p1 contr0p05 > .../analysis_1.log`. Outputs:
   `output/dflash-lora/backbones/{controls,dynamism,probes}/`. Individual tools:
   - `scripts/dflash_port/gendiag/controls.py RECIPE --tier newmix24k --split val --per-category 100 --out …`
   - `scripts/dflash_port/backbones/dynamism.py RECIPE --tier newmix24k --out …` (ρ, dynamic share, η², effective rank,
     k90, PCA spectrum; per module, type, layer, pooled; generation ms per prompt; parameter counts per part)
   - `scripts/dflash_port/backbones/probes.py RECIPE --tier newmix24k {attention|denoise|film|hyperconv|mlp} --out …`
3. Loss attribution (§7.5): rerun a snapshot with `GENDIAG_DIR=… GENDIAG_INTERVAL=… GENDIAG_SNAPSHOTS=…` (token groups
   reader / backbone / unembed / static); static share from controls `bias_only` vs `own` vs `base`.
4. Cost (§7.7): `smoke_table.py` (per-update cost) and the run records / W&B.
5. Not yet written: module knockouts (§7.4; model on `scripts/dflash_port/analysis/knockouts.py`).
| I-16 | Comparability after the first results (2026-11-27) | The 8 backbone arms keep identical settings (multiplier 1/32, lr 1e-4) so they compare cleanly with each other. Against the big generator they differ also in (a) how the static part is trained (A0/B0 as a plain static LoRA vs head biases + heads) and (b) the readout scale. Proposed ablation (prepared, **not run**: launching an 11th training beyond the user's 10 was blocked by the session's permission check, so it waits for the user): M with `unembed_multiplier: 0.125` (recipe `backbones/mlp_um8.yaml`, smoke `smoke_mlp_um8.yaml`, matrix `backbones24k_mlp_um8.yaml`), to measure (b). The report states both confounds. | First results: M, A1 ≈ static (dynamic share ≤ 0.05), PROGRESS 2026-11-27. |
