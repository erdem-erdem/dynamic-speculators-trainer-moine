# Weight-generation literature → small generators for the DFlash drafter (2026-11-23)

Purpose: see how recent prompt/text/context-to-weights work builds its generators (architecture, output regime,
objective, size, conditioning) and turn that into concrete **< 50M / < 100M** generator designs for our setting.
Brainstorm document: measurements are the papers' (as read), proposals are untested. Visual explainer (method workflows, why our generator was 449M–1.1B, taxonomy, costs): https://claude.ai/artifact/CLw4gkgDmSdGGGsRFuXgx8 (source `pages/weightgen_atlas.html`). Index of all ideas:
[FUTURE_DIRECTIONS.md](FUTURE_DIRECTIONS.md); new IDs here are `W1…` and are cross-linked there.

**Reading quality.** DnD, T2L, D2L, Zhyper, P2P, SHINE, Generative Adapter, MoEGen, LoRA-Gen and ORAL were read
from the arXiv HTML. The first ~40K characters of each were read word for word; appendices were often only
summarised. Numbers marked † come from those summaries or from figures. HyperDreamBooth, Hyperdecoders, MEND,
VeRA, LoRA-XS, X-LoRA, LoRA-Flow and Arrow are cited from memory and not re-read here.

## 0. Our setting in one paragraph (what any design must fit)

- **Target.** We adapt 20 attention modules (q/k/v/o × 5 layers) of the DFlash drafter. The model dimensions
  are d = 4096 and kv = 1024.
- **Cost of one rank unit.** One rank unit across all 20 modules costs **133,120 parameters**. Per layer that
  is q 8192 + k 5120 + v 5120 + o 8192.
- **Static r64.** Static r64 is therefore 8.52M parameters.
- **Conditioning today.** The input is the last prompt token's states from 5 verifier layers (20,480 values)
  plus log prompt length.
- **Where the size goes.** In the big generator (449M), 437M sits in the A/B heads. In A·M·B (23.6M), the
  pieces are roughly:
  - encoder first layer (20,481 → 512): 10.5M;
  - static A/B: 8.5M;
  - M heads (256 → 64², per type): 4.2M;
  - trunk: about 0.4M.

**A·M·B therefore drops below 10M once the encoder is slimmed and the core is smaller than r².**

**What GENDIAG and the controls say the generator must overcome:**
- It does not read the prompt beyond its domain. Swapping in the domain-mean ΔW costs A·M·B only −0.005 τ.
- ΔW varies across prompts in only 2–3 directions.
- Making the generator bigger (66M → 2.2B) did nothing.

## 1. The papers, side by side

| Work | Condition → encoder | Generator | Output regime | Size (gen / generated) | Objective | Granularity |
|---|---|---|---|---|---|---|
| **DnD** (2506.16406) | batch of 16–128 unlabeled prompts → frozen Sentence-BERT MiniLM | cascaded "hyper-convolutional" decoder (ConvW/ConvH/ConvL over [N,L,C]) | all layers' LoRA, tokenised into padded segments (RPG style), one shot | not reported | **MSE to checkpoints**: per dataset, a LoRA trajectory with one save per step (50–200 steps after a pre-train); random prompt batch paired with a random checkpoint of the same dataset | dataset |
| **T2L** (2506.06105) | task description → gte-large (1024) → Linear 64 + LN | MLP: concat [task 64, module 32, layer 32] → 512 → 3 residual blocks; heads differ | **L**: A and B together (55M); **M**: one shared head emits A *or* B, chosen by an embedding (34M); **S**: **one rank row at a time**, with a rank embedding (**4.9M**) | 5–55M / r8 q,v of Mistral-7B (3.4M) | SFT end to end (beats reconstruction by +4.5 avg); reconstruction = L1 on z-scored LoRA library | task |
| **D2L** (2602.15902) | the document → **the base LLM's own per-token, per-layer activations** (detached) | Perceiver: **r = 8 latent queries per layer** cross-attend to Z_{l−1}; each latent → one row of A and one column of B; learnable α_l | rank-r LoRA per layer (down_proj); chunks concatenated along rank (r·K) | 309M / gemma-2-2b r8 | **context distillation, KL**(teacher with doc ‖ student with LoRA), top-16 logits; KL > NTP (0.819 vs 0.763) | instance (document) |
| **Zhyper** (2510.19733) | description → gte-large | 3-layer MLP (128 → 512 → 512) with type and layer embeddings | **diag: z ∈ R^r between static trained A, B**: ΔW = A·diag(z)·B; square: r×r | **4.2M total** (r8) vs T2L 55–110M | SFT end to end | task / culture |
| **P2P** (2510.16282) | user profile (summary + retrieved history) → frozen Qwen3-Emb-4B | T2L-style MLP + module/depth embeddings | full A, B r8 q,v | not given | SFT end to end | user |
| **Generative Adapter** (2411.05877) | context → frozen base LM hidden states of block l−1, per token | **bilinear**: ΔW = A1A2 · (Σ_m h_m h_mᵀ) · B1B2; streaming S ∈ R^{d_r×d_r}; **SVD normalisation** (σ → 1), rank-128 truncation | additive update on attn o_proj | ~500M / 32M | pretrain: reconstruct + complete (NTP) on 1B tokens, then instruction tuning | instance (streaming) |
| **SHINE** (2602.06358) | context + M learnable **memory tokens** through the frozen LLM with a trainable "meta LoRA"; memory states at all L layers | 4-layer "M2P" transformer alternating attention over layers and over memory slots; output sliced into A, B | rank-8 LoRA, all layers | ~0.17·P† / r8 | 6B-token reconstruct/complete pretraining → instruction tuning | instance |
| **MoEGen** (2608.03275) | input → frozen Qwen3-Emb-0.6B | router over **8 expert codes** (32-d, top-2) → **~4K-parameter** shared hypernet maps [learned row coordinate p_j, code] → one row of A | **generates A only**; B static (zero init) | ~50M total, mostly static B and coordinates; hypernet ~4K | LM loss + Switch load balancing | instance |
| **LoRA-Gen** (2506.11638) | system prompt → cloud LLM with **one learned meta token per edge layer** | per-layer router (MLP + BN) over **8 LoRA experts**, top-2 | **mixture coefficients** over a static expert library, merged | experts r16 | LM + coefficient-of-variation balance loss (α = 0.01) | task |
| **ORAL / Cond P-Diff / RPG** (2503.24354, 2408.01415) | task text (CLIP/BERT) + architecture string | recurrent (Mamba) + 1D-conv diffusion over weight tokens | full ΔW tokens | "hundreds of M"† | noise-prediction MSE on collected LoRAs (18 LoRAs in Exp 4) | task |

**From memory (not re-read):**
- **HyperDreamBooth.** Predicts a rank-1 "LiDB" adapter inside a frozen random subspace, about 30K generated
  numbers. This is followed by a short fine-tune.
- **Hyperdecoders.** Per-instance adapters generated from the encoder. In T2L's table they score 67.3 vs
  T2L-L 67.7.
- **MEND.** Edits exploit the rank-1 structure of a gradient (u ⊗ δ) and transform each factor with a small MLP.
- **VeRA.** Frozen random A, B; only the vectors d ∈ R^r and b ∈ R^out are trained.
- **LoRA-XS.** Frozen SVD bases with a trained r×r core.
- **X-LoRA / LoRA-Flow.** Tiny per-token or per-layer gates over LoRA experts, computed from hidden states.
- **Arrow.** A parameter-free router: hidden states are projected onto each expert LoRA's top singular vector.

## 2. Cross-cutting insights

1. **The "conditioning premium" over the best static or multi-task adapter is small everywhere.** We are not
   unusually bad.
   - **T2L.** Multi-task LoRA scores 66.3; T2L-L 67.7 (+1.4); T2L-S 65.9 (−0.4). Random-string descriptions
     still score 68.2 against a 55.8 base, so most of the gain is a "mean adapter".
   - **Zhyper.** MTL 65.4 vs 65.9.
   - **MoEGen.** Without routing 59.8 vs 61.5.
   - **P2P.** A *random* profile keeps most of the gain (F1 .553 vs .562; MT-LoRA .509). A shuffled profile
     scores .521.
   - **LoRA-Gen and ORAL.** Within about 1 point of plain LoRA.
   - **Ours.** At 102K, A·M·B beats static by +0.081 τ and the big generator by +0.135. That is 29–49 % of
     static's own gain over base, which is *larger* than the papers'. The difference is that ours is
     explained by domain routing.

   **Implication:** judge every new generator against the matched static and the domain-mean ΔW, as we
   already do. Do not expect a size increase to change the premium.

2. **Small factorised generators match large ones within noise.**
   - Zhyper at 4.2M is within 0.5 of T2L at 110M.
   - T2L-M (34M) is within 0.2 of T2L-L (55M).
   - MoEGen's hypernetwork has about 4K parameters.
   - What does matter: S (one rank at a time, 5M) loses about 1.8 to L and does not benefit from more tasks.
     Generating *full factors* through a narrow head costs something; generating a *small core between
     static factors* does not.

   **Implication:** the budget should go to (a) the static basis and (b) the reading mechanism, not to heads.
   This matches GENDIAG.

3. **Every successful *instance-level* generator reads per-token features of the base model.** D2L (Perceiver
   over every token, every layer), SHINE (memory tokens through the LLM), Generative Adapter (Σ h hᵀ over
   tokens) and Hyperdecoders all do. The task-level ones (T2L, Zhyper, DnD, ORAL) use one pooled
   sentence-encoder vector, which is roughly what our last-token summary is.
   - D2L's needle-in-a-haystack retrieval is the strongest evidence in the field that a generated adapter
     carries input-specific information. That came from per-token reading plus a KL objective on queries
     about the document.
   - **Our generator conditions on one token**, and the measurements show it routes by domain: exactly the
     information that survives a pooled summary. This is the main lever we have not tried (M8 and the D2L
     Perceiver are open in FUTURE_DIRECTIONS §4).

4. **The objective matters more than the architecture.**
   - T2L: end-to-end SFT beats reconstruction by 4.5. Reconstruction fails zero-shot because functionally
     similar LoRAs are not close in weight space (Appendix D: weight cosine is uncorrelated with description
     similarity).
   - D2L: KL distillation beats NTP.
   - Generative Adapter: a reconstruction-only loss gives completion PPL 34 vs 7.4.
   - DnD is the exception: MSE to checkpoints works for it, but its checkpoints come from *one short
     trajectory per dataset*, so the targets are tightly clustered.

   **For us:** keep the end-to-end KL objective. Use reconstruction (DnD style, onto per-cluster checkpoints)
   only as a warm start or regulariser, never alone.

5. **What the condition actually is matters.**
   - DnD: prompts beat prompt+answer (51.6 vs 27.0). Answers are long and code-like, and the encoder
     saturates.
   - T2L: random descriptions lose 24 points. The encoder choice barely matters (gte vs Mistral last token:
     65.9 vs 65.6).
   - MoEGen: dropping the external encoder for the backbone's last token costs 0.7.
   - P2P: the embedding model's size is not monotone (4B > 8B).

   **Implication:** a better *encoder* will not unlock reading. The bottleneck is the information in a
   single summary vector and whether the objective forces its use.

6. **Collapse is acknowledged but almost never measured.**
   - Mixtures add balance losses: Switch-style in MoEGen; CV² with α = 0.01 in LoRA-Gen, where removing it
     cost 1.2. Their routers otherwise "pick a fixed small set of experts".
   - Generative Adapter's raw outer product is unstable (singular values skewed) and needs SVD normalisation.
   - No paper reports twins, swap controls or effective rank of ΔW, as we do.

   Our reading controls are stricter than the field's. That is worth stating when we write this up.

7. **Initialisation.**
   - T2L: Bias-HyperInit (zero head weights, bias = standard LoRA init) is needed for stability.
   - MoEGen: zero-initialised static B.
   - Ours: zero head + bias, and A·M·B starts exactly at the static LoRA.

   Nothing new to borrow here. Output z-scoring (T2L reconstruction) and SVD normalisation (Generative
   Adapter) are the two output normalisations available.

8. **Granularity choices we have not exploited.**
   - DnD conditions on a *set* of 16–128 prompts from one distribution, and its generator is effectively a
     dataset-to-adapter map.
   - LoRA-Gen and T2L are task- or system-prompt-level.
   - D2L composes adapters from chunks by concatenating along rank.

   Given that our generators are domain routers, a **set- or session-conditioned generator** (DnD style:
   condition on the last N requests of a stream or tenant) is a natural serving fit. It amortises generation
   and merging, and the generated LoRA can be merged once and served at static-LoRA cost.

## 3. Design space for a < 50M generator (axes, with what the literature says)

| Axis | Options (ours → borrowed) | Literature signal |
|---|---|---|
| **What is generated** | full A, B (big gen) · r×r core (A·M·B) · **r-vector diag (Zhyper)** · **one factor only (MoEGen)** · **rank rows one at a time (T2L-S)** · **mixture coefficients over static experts (LoRA-Gen)** · VeRA-style scaling vectors on frozen random bases · (no:) diffusion weight tokens | small outputs ≈ large ones; only "full factors via narrow head" lost a little |
| **Static basis** | jointly trained A, B (A·M·B) · frozen SVD of a high-rank static (LoRA-XS / C-full) · K expert LoRAs (per-domain init) · frozen random (VeRA, HyperDreamBooth) | MoEGen and Zhyper both keep one factor or both static |
| **Reading** | last token, 5 layers (now) · mean or attention pool over prompt tokens (M8) · **Perceiver latents = rank rows (D2L)** · **Σ_t h_t h_tᵀ bilinear (GA)** · **memory tokens through the drafter (SHINE)** · prompt set / session (DnD) | per-token reading is what instance-level winners share |
| **Encoder width** | 20,481 → 512 (10.5M) · shared per-layer 4096 → 128 (0.5M) · frozen PCA or random projection (0 trained) | encoder choice barely matters (T2L, P2P, MoEGen) |
| **Objective** | KL to verifier (now) · + reconstruction warm start (DnD/T2L) · + balance loss (mixtures) · + swap-margin / condition dropout (ours, open) · reconstruct/complete pretraining (GA, SHINE) | end to end > reconstruction; KL > NTP |
| **Granularity** | per prompt (now) · per DFlash block / token (X-LoRA, LoRA-Flow, G6) · per session (DnD) | unclear; nobody compares directly except MoEGen (instance vs task MoE-LoRA) |

## 4. Proposed small generators (new IDs W1–W10; parameter counts computed for our 20 modules)

Unless stated, every design uses the **slim encoder E-s**: a shared Linear(4096 → 128) on each of the 5
verifier layers, concatenated (640), then 640 → 256 → 32. That is ≈ 0.6M instead of 10.5M. Every design is
also read with the existing controls (twin, domain-mean ΔW, cross-domain swap).

| ID | Design | Borrowed from | Total params | What it tests |
|---|---|---|---|---|
| **W1** | **A·M·B-slim**: today's A·M·B with E-s | — | ≈ 13.6M (static 8.5 + M heads 4.2 + encoder 0.6 + trunk 0.3) | Is the 10.5M encoder layer needed? Expected ≈ A·M·B, given insight 5. Cheapest first run |
| **W2** | **Zhyper-diag**: ΔW = B·diag(1 + s(x))·A, A, B joint, s ∈ R^64 per module (per-module heads: 20 × 256×64 = 0.33M) | Zhyper | ≈ 9.8M | Is r² dynamism needed, or does 64 numbers per module carry the domain routing? Differs from our C-diag because A, B are *trained jointly* (no SVD basis needed: Zhyper shows joint training aligns them) |
| **W3** | **Mix-K at static parity**: 8 experts × r8 (= 8.5M, same as static r64) + per-layer gates (20 × 8 coefficients), top-2 or soft, CV² balance loss α = 0.01; experts initialised from per-domain statics, or random | LoRA-Gen, MoEGen, our G1 / Mix-K | ≈ 9.5M | The fairest "dynamic vs static" at an *identical* adapter budget. Arrow-style parameter-free routing as the zero-parameter control |
| **W4** | **T2L-S full factors**: generate every rank row of A and B from [z, module, layer, rank-embedding] through two shared row heads per type (256 → 4096 / 256 → out), optional static bias | T2L-S | ≈ 7.7M (heads 6.8M; +8.5M if static bias) | Is the big generator's +0.054 over A·M·B about *free A, B directions* or about head size? If W4 ≈ big generator, the 449M is unnecessary |
| **W5** | **MoEGen one-factor**: static B (zero init), A generated as Σ_i w_i(x)·H([p_j, code_i]), with learned row coordinates p_j | MoEGen, our G4 | ≈ 5.2M (coords 4 × 4096×64 ≈ 1.05M, static B 3.3M, trunk 0.9M, hypernet ~4K) | Generating input-side directions only. Cheap; the closest published analogue of "routing at instance level" |
| **W6** | **Bilinear prompt-covariance core**: M(x) = I + α·norm(P_A · (1/T Σ_t h_t h_tᵀ) · P_Bᵀ), P_A, P_B ∈ R^{64×4096} per type, h_t = verifier per-token prompt states (one layer or a mix), norm = SVD (σ → 1) or Frobenius | Generative Adapter | ≈ 8.5 + 2.1 + 0.9 ≈ 11.5M | **A reading mechanism that cannot ignore tokens**: M depends on second-moment statistics of the whole prompt, not one token. Needs per-token features in the store (see §5) |
| **W7** | **Perceiver core**: 64 learnable latents per layer (= rank rows) cross-attend (d = 256, 1–2 blocks) over the prompt's per-token verifier states; latent i → row i of M (64 values), or a diag entry | D2L, scaled down | ≈ 8.5 + 1.5–3M | The D2L recipe at ~1 % of its size. Latents = rank directions gives an interpretable map: which tokens drive which direction |
| **W8** | **Drafter-as-encoder (memory tokens)**: append m = 8 learnable tokens to the prompt in the *drafter* (frozen, or with its own LoRA off) and read their final states → W2/A·M·B heads | SHINE | ≈ 9–13M (no 20,481-wide encoder) | Uses the drafter's own representation, so it costs no encoder parameters. Needs a drafter forward on the prompt (at prefill, done once) |
| **W9** | **Session/set generator**: condition on a set of N = 16–64 recent prompts (our set pooling already exists, max_examples), generate once, merge, serve at static cost | DnD | same as host design | Matches what the generators actually learn (domain), and is the cheapest serving mode. Evaluate per domain stream and mixed stream |
| **W10** | **Learned one-step test-time update**: ΔW(x) = B·P(g(x))·A where g(x) = gradient of the drafter's KL on the *prompt tokens* projected into the r-space (rank ≤ T), P a learned diag or r×r preconditioner | MEND, our A3 (prompt TTT) | ≈ 8.5M + tiny | A per-prompt signal that is input-specific by construction. Speculative: needs prompt-token targets at prefill and a backward through the drafter |

Two literature methods are deliberately **not** proposed:
- **Diffusion generators (ORAL, Cond P-Diff, RPG).** They are task-level, need a library of checkpoints per
  condition, are hundreds of M in size, and match plain LoRA at best.
- **DnD's hyper-convolutional decoder.** It generates every weight and was never ablated for size.

From DnD we keep only the ideas: the prompt set as the condition (W9), and the checkpoint-trajectory warm
start (below).

**Objective add-ons that can be applied to any W design:**
- **O1, DnD/T2L warm start.**
  1. Cluster the 102K prompts (k = 32–64) on the verifier summary.
  2. Fine-tune the static r64 briefly per cluster, saving every N steps to get a trajectory (DnD).
  3. Pretrain the generator by MSE onto these per-cluster factors or cores.
  4. Then train end to end with KL.

  The per-cluster checkpoints double as the routing ceiling (FUTURE_DIRECTIONS §5 A1): if per-cluster oracles
  do not beat static, no generator will.
- **O2, balance loss.** CV² (LoRA-Gen) or Switch-style balancing for W3 and W5.
- **O3, reconstruct + complete pretraining (GA, SHINE).** A self-supervised stage where the generator, seeing
  the prompt, must help the drafter predict the *prompt's own continuation*. It is cheap with stored data and
  forces token-level reading before the response loss.
- **O4.** The swap-margin loss and condition dropout from FUTURE_DIRECTIONS §3 apply unchanged.

## 5b. New backbones beyond the MLP (brainstorm 2026-11-26, IDs X1–X12)

**Framing.** Swapping the MLP for a transformer, a diffusion model or a convolution helps in only three ways:
- **(i) Information access.** It lets the generator see more than the 32-d last-token code.
- **(ii) Structural bias.** Layers coordinate with each other, and the GL(r) gauge freedom of LoRA is not
  wasted.
- **(iii) Output compactness.** Full-rank or high-rank ΔW comes from few numbers.

A new backbone fed only the same z cannot add prompt information. GENDIAG showed that z carries roughly the
domain.

| ID | Backbone | Literature example | Axis | Size | Cost | Note |
|---|---|---|---|---|---|---|
| X1 | **Weight-slot transformer.** 20 module tokens (5 layers × q/k/v/o, layer and type embeddings as positions) self-attend, cross-attend to prompt features, and each emits its diag or core rows | HyperTransformer (2201.04182): weight-slice tokens with positional "weight embeddings"; IGPG (2504.02012): inter-layer coherence | ii (+i with per-token cross-attention) | ≈ 3–4M + static 8.5M | Medium (High if per-token) | The direct MLP → attention replacement. Today each module decodes independently from a shared z |
| X2 | **Perceiver reader over verifier per-token states** (or the verifier's prefill KV) | D2L (2602.15902) | i | 1.5–3M | High | = W7. The KV is computed anyway at serving; for training, recompute the verifier prefill or store a projection |
| X3 | **SSM / long-conv reader** (Mamba / Hyena style) over prompt tokens → z or slot queries | RPG/ORAL use Mamba over weight tokens | i | ≈ 1–2M | High (same store as X2) | A cheaper linear-time alternative to X2 |
| X4 | **Iterative refinement generator (diffusion-like, deterministic).** M₀ = static; for k = 1..K, M_k = M_{k−1} + f(M_{k−1}, prompt, feedback_k), shared f, unrolled, end-to-end KL, noise injected during training | Iterative amortised inference; learned optimisers; the existing `feedback_dim` hook | i + ii | ≈ 1–2M | Medium | The feedback can be the drafter's error on the prompt tail (see X10) |
| X5 | **Conditional diffusion / flow prior over compact ΔW** (diag 1,280 or core 81,920 numbers per prompt) with classifier-free guidance on the prompt | G.pt (2209.12892), Tina (2405.14132), p-diff, ORAL, D2NWG | ii (+sampling) | small DiT ≈ 3–6M | Very high (needs a target library: O1 per-cluster checkpoints) | Only worth it with a selection rule that exploits sampling (X10) |
| X6 | **VQ codebook + autoregressive code picker.** A codebook of core "atoms"; a small transformer picks one code per module slot in order | IGPG (2504.02012): VQ-VAE + GPT-2 prior over weight tokens | ii | ≈ 2M | Medium–High | Discrete routing that generalises Mix-K (W3); a natural fit for a domain-router finding |
| X7 | **Spectral generator.** Generate n FourierFT/DCT coefficients per module at fixed random frequencies; ΔW = IDFT (full rank) | FourierFT (2405.03003), sDCTFT (2410.09103) | iii | head ≈ 1M (n = 1,000) | Medium | First check that a *static* FourierFT drafter matches static LoRA |
| X8 | **Kronecker / tensor generator.** ΔW = Σ_k G_k(x) ⊗ S_k with small generated G_k and static S_k (LoKr / Compacter / tensor-train style) | KronA, Compacter, LoRETTA | iii | < 1M head | Medium | Full-rank structure from ~64·K numbers |
| X9 | **Implicit (coordinate) generator.** Row or entry = f(Fourier(layer, module, row), z); rank is free | NeRN (2212.13554), MoEGen row coordinates | iii | 0.2–1M | Medium | Per-entry evaluation is compute heavy; per-row ≈ T2L-S (W4) |
| X10 | **Verifier-in-the-loop selection.** At prefill, score K candidate ΔW (generator samples, Mix-K top-k, X5 samples) by *prompt-replay acceptance*: the drafter predicts the prompt's last tokens from verifier features that are already computed. Pick or blend the best | MEND / TTT ideas; best-of-N | i | 0 extra | Medium | The prompt is a free per-request self-supervised signal at serving. Caveat: prompt text ≠ response text |
| X11 | **GL(r)-aware output.** Generate only basis-invariant quantities (core or diag in a canonical SVD basis) or canonicalise A, B | Learning on LoRAs (2410.04207) | ii | — | Low | Explains why A·M·B and Zhyper are parameter-efficient: full A, B heads spend capacity on gauge freedom |
| X12 | **Mixture-of-generators trunk.** Top-k expert MLPs or decoders in the trunk, routed by z | MoEGen, MoE | ii | ≈ +1–2M | Low | Cheap; tests whether a single trunk is the bottleneck (unlikely given GENDIAG) |

**Recommended exploration order.**
1. X11 needs no new runs. Adopt it as a design rule.
2. **X1 on z only**, to isolate the backbone change: does attention among module slots help when the
   information is unchanged?
3. **X4 + X10 together.** Prompt-replay feedback is the cheapest new information source and needs no store
   change. It needs only the last-K prompt tokens' verifier features, which are already among the
   per-token features we would store for M8.
4. One per-token reader: **X2, or X3 as its cheaper form**.
5. X5 and X6 only once O1's per-cluster library exists and shows a routing ceiling above static.
6. X7 and X8: a static pilot first.

## 5. Practical notes

- **Per-token features (W6, W7).**
  - The store keeps the last prompt token's 5-layer states only. Per-token storage at 20,480 values per
    token is about 40 KB/token in bf16, too much for 102K prompts × ~500 tokens.
  - Options: store one verifier layer, projected to 256–512 with a fixed random or PCA matrix (≈ 0.5–1 KB per
    token); or keep a capped window (the last 128 tokens).
  - W6 needs only a running r×r or d_p×d_p second moment per prompt, which can be precomputed at fill time
    (e.g. 512² floats per prompt after projection). That is the cheapest per-token reader to store.
- **Serving.** W2 and W3 generate ≤ 1,280 numbers per prompt, and W9 once per session. All of them merge into
  a rank-64 LoRA, so serving cost equals static LoRA once the coefficients are computed.
- **Order.** The suggested first batch costs about 1 GPU-day at 24K, followed by the 102K finalists:
  1. W1 (sanity: encoder size);
  2. W2 and W3 (parity with static);
  3. W4 (is the big generator needed);
  4. then a reading mechanism, W6 or W7, only if W1–W4 confirm that routing saturates.

## 6. Sources

- Drag-and-Drop LLMs: https://arxiv.org/abs/2506.16406
- Text-to-LoRA: https://arxiv.org/abs/2506.06105
- Doc-to-LoRA: https://arxiv.org/abs/2602.15902
- Zhyper: https://arxiv.org/abs/2510.19733
- Profile-to-PEFT: https://arxiv.org/abs/2510.16282
- Generative Adapter: https://arxiv.org/abs/2411.05877
- SHINE: https://arxiv.org/abs/2602.06358
- MoEGen: https://arxiv.org/abs/2608.03275
- LoRA-Gen: https://arxiv.org/abs/2506.11638
- ORAL: https://arxiv.org/abs/2503.24354
- Cond P-Diff: https://arxiv.org/abs/2408.01415
- HyperTransformer: https://arxiv.org/abs/2201.04182 · IGPG: https://arxiv.org/abs/2504.02012 · G.pt: https://arxiv.org/abs/2209.12892 · Tina: https://arxiv.org/abs/2405.14132 · Learning on LoRAs: https://arxiv.org/abs/2410.04207 · FourierFT: https://arxiv.org/abs/2405.03003 · sDCTFT: https://arxiv.org/abs/2410.09103 · NeRN: https://arxiv.org/abs/2212.13554
- Task-routed LoRA drafters for speculative decoding (closest speculative-decoding work found; hard prompt
  classifier, no generator): https://arxiv.org/abs/2505.08600
