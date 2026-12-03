# Long-horizon generator: the full list of questions (2026-12-03)

> Scenario (user, 2026-12-03): the drafter drifts over long generations, and windows of those generations carry
> answer-specific information. A generator that re-emits a LoRA every K tokens from such windows could (1) stop the
> drift and (2) make the drafter progressively better on the request.
>
> **Group A:** the choices that only exist because of this scenario.
> **Group B:** what every scenario needs (data, evaluation, measurement, infrastructure).
>
> Status: **✓** = already met (measured or hit in practice, source given). **○** = not met yet.

## A. Scenario-specific: training a generator that refreshes every K tokens from windows

### A1. Premise: what is shown and what is not
- ✓ **The drafter drifts:**
  - NEWMIX: τ 5.00 → 2.84 from 2–3K to 15–16K tokens.
  - Nemotron: τ 4.12 → 2.47, slope −0.180 per 1K tokens, 93 % of answers decline.
  - Per domain: math −0.24, stem −0.21, code −0.10.
  - The target's own confidence rises (0.84 → 0.90), so the drift is on the drafter side (`ROADMAP.md` R0).
- ✓ **Windows carry answer-specific information when averaged; the last-token state does not** (`WINPROBE.md`):
  - Random-place top-1 is 0.57–0.71 for the target mean, against about 1 % chance.
- ○ **Information is not need.** GENDIAG (4K no-think): only ≈ 1 % of the gradient energy was row-specific. Whether
  long answers *need* different adapters at each window (the split-half gradient budget at cut points) is untested.
  This is the central open question.
- ○ **Information vs need alignment:** do similar windows want similar adapters (RSA / CKA / kNN between window
  features and gradients)?
- ○ **"Progressively better" is unshown:**
  - Needs an upper bound: an oracle M* fitted on window k and scored on windows k+1 … k+8 (F4).
  - Also how fast an adapter goes stale.
- ○ **Is the drift a long-context problem at all?** Truncating the drafter's context to the last W tokens (F1). If τ
  recovers, the far context belongs in weights.
- ○ **Is the per-answer signal lexical or copy-like?**
  - WINPROBE: layer 2 identifies answers best, which hints at lexical.
  - An n-gram baseline would test it, and so would the share of late tokens that repeat an earlier n-gram (F2).

### A2. Refresh schedule
- ○ **Period K:** 0 (prompt only, today), 256, 512, 1,024, 2,048. One generator trained across all K, or one per K.
- ○ **Trigger:** fixed period, or an event (`</think>`, an acceptance drop, a learned gate).
- ○ **Old and new adapter:** hard switch, learned blend, or a moving average.
- ✓ **Phase change at `</think>`:**
  - The reply after it behaves differently: τ is 4.58 in the answer phase against 3.57 in reasoning (Nemotron).
  - End windows differ from reasoning windows in WINPROBE.
  - ○ So: a separate regime, a reset, or a phase input?
- ○ **Cold start:** the first adapter comes from the prompt (P = 0 already beats static at 4K, `AMB_RANK.md`).

### A3. The window (what the generator reads)
- ✓ **Length:** 512 / 1,024 / 2,048. Longer windows identify their answer better (WINPROBE).
  - ○ Longer than 2,048?
  - ○ Multi-scale (prompt + far + recent)?
- ✓ **Placement matters.**
  - The very end is the final reply, a different text.
  - Training windows must be cut at refresh points inside the reasoning, not only `[-k:]`.
  - Random places were the hardest test (WINPROBE).
- ○ **Shape:** a trailing window of fixed length, or everything since the last refresh; overlapping or disjoint
  windows between refreshes.
- ○ **Prompt:** include it in the generator input, or not.
- ✓ **Short answers:** windows hit the answer start (30 % of 2,048 windows; stem and chat rarely fit two windows).
  ○ Padding / masking rule for the generator.

### A4. The generator's input representation
- ✓ **Pooling:** the window mean is far above the last token (+51 to +91 points of retrieval).
  - ○ Learned pooling (attention / Perceiver) is untested.
- ✓ **Target layers:**
  - Layer 2 was best for answer identity; the aux concat (2–34) is the drafter's own input.
  - ○ Which layers serve the *need*, not just identity?
- ✓ **Normalisation and geometry:**
  - Raw geometry misleads (massive activations; MLP features with 51–60 % of variance in one direction).
  - Whitening reordered the ranking. ○ The generator's input normalisation must be chosen deliberately.
- ✓ **UltraBERT:**
  - Strongest after whitening (150M full answer: 0.85 / 0.91); 380M brings no gain.
  - ○ Serving costs:
    - a second model;
    - a separate tokenizer (text has to be rebuilt from Qwen tokens; done exactly in WINPROBE);
    - latency at every refresh;
    - full-answer input costs O(n) per refresh (O(n²) per request), while window-only is cheaper but weaker;
    - 32K limit; remote code under transformers 5.
- ✓ **SAE up-projection:**
  - L18 missed the quality gate; the raw-score gain is a geometry effect, not shown to be extra information.
  - ○ Its own training data and serving cost.
- ✓ **MLP up-projection:** almost lossless per token, but anisotropic, so it needs normalisation before use.
- ○ **Where the input comes from:**
  - The target states at the refresh point are free in serving; an external encoder is not.
  - Online extraction vs a precomputed store.
- Parked by the user (`FUTURE_DIRECTIONS.md` §4): drafter errors / verification feedback as input, incremental
  refresh, LoRA-bank mixing, triggered refresh, window-reading generator variants, position-only baseline, static
  long LoRA.

### A5. Generator formulation
- ○ **Formulation:**
  - P-A: adapter = G(window).
  - P-B: a learned update rule, ΔM from what just happened.
  - P-C: context → weights (memory).
- ○ **Stateless vs stateful:**
  - Stateless: each refresh from scratch.
  - Stateful: a recurrent state, ΔM increments, memory across refreshes.
  - Reset rules (at `</think>`); state size per request.
- ✓ **Output:** the AMB core M (64×64 per module today). Rank: quality rises up to r256–r512, then flat
  (`AMB_RANK.md`).
  - ○ Full M vs increment vs mixing coefficients.
- ✓ **Encoder collapse has happened in generator trainings (user).**
  - GENDIAG: the variation is alive but category-structured (η² ≈ 0.7, ≈ 4 directions).
  - Eight token backbones ≈ static; a contrastive loss (λ 0.1) passes the reading gate at equal τ (`BACKBONES.md`).
  - ○ Bottleneck size (32 today) vs no down-projection vs up-projection (R4).
- ○ **Where the adapter acts:**
  - q/k/v/o (today), q/o only, or a block-wise KV LoRA path.
  - This decides whether a refresh invalidates the drafter's cached context K/V: stale vs recompute.
- ○ **Initialisation:** from the short AMB checkpoint or from scratch; a static long LoRA as the base plus a dynamic
  residual.

### A6. Training objective and procedure
- ○ **Cut-point objective:** condition at c, loss on [c, c+K); one model for all K.
- ○ **Unrolled training** (truncated backprop through time) for stateful generators, on-policy over the sequence of
  adapters.
- ○ **Loss:** KL vs a differentiable τ surrogate; weighted towards late positions (to match the area-under-gain
  metric).
- ○ **Oracle M\* imitation** as a dense auxiliary target.
- ✓ **Guarding against an input the generator ignores:**
  - Reading controls (own window vs another answer's window at the same position).
  - Contrastive loss; a positive control with synthetic answers that carry planted per-answer regularities.
- ✓ **Memorisation risk:** extra capacity on a weak signal (GENDIAG 4K).
- ○ **Keep short-answer quality:** mix thinking and no-think data.

### A7. Serving consequences specific to refreshing
- ○ **Context K/V after a refresh:** keep stale or recompute.
- ○ **Cost per refresh:** generator forward + reader forward; latency budget.
- ○ **Batching:** per-request adapter state in a batch (punica-style bmm), CUDA graphs.
- ○ **vLLM:** the DFlash serving export is not implemented (`serving/bundle.py`).

### A8. Diagnostics that choose the settings
- ✓ **Input distinctness:** WINPROBE (retrieval, η², PR, CKA, whitening).
- ○ **Need:** the split-half gradient budget at window cut points (`gendiag/direction.py` exists).
- ○ **Alignment:** RSA / CKA / kNN between features and gradients.
- ○ **F1–F5:** context truncation, copy-like signal, does feedback predict errors, oracle staleness, existing
  generators refreshed.
- ○ **Lexical baseline.**

## B. Needed in every scenario

### B1. Training data
- ✓ **Long thinking answers exist only as pilots:** Nemotron 2,400 answers; NEWMIX thinking pilot 2,400.
  - ○ R1 production (keep answers > 4K) has not run.
  - ○ NEWMIX 102K thinking train set not generated.
- ✓ **Generation cost:**
  - 2,060–4,120 tokens/s per GPU with thinking (≈ 10K without).
  - 107K prompts ≈ 8 h on 8 GPUs; the 1.2M pool ≈ 3.9 days.
  - KV-cache preemptions; concurrency cap ≈ 96 per server.
- ✓ **Quality issues:**
  - NEWMIX thinking pilot: capped at 32K 1.3 %, loops 0.5 %, no `</think>` 1.1 %.
  - Nemotron pilot: 34 capped and 13 looping of 2,400; 11 capped in the 800 WINPROBE answers.
  - Duplicated prompts (7 in the pilot).
- ✓ **Length is domain-bound:**
  - Long answers are math, code, formal, physics; chat and roleplay barely pass 4K.
  - Share > 4K: math 98.5 %, code 83.5 %, stem 26.7 %, chat 6.3 %.
  - So late positions are survivor-biased. ○ Balance by tokens beyond 4K rather than by rows.
- ○ **Prompt source:** Nemotron vs NEWMIX v4 (6 domains) vs the new 6-domain set (`new_training_resources/`).
- ✓ **Sampling:** T 0.6 / top-p 0.95 / top-k 20, fixed seed per request. No FP8 KV cache, since it changes the target's
  distribution.
- ✓ **Provenance** (vLLM command, patches, checkpoint hashes) for every generation.
- ○ **Both serving modes:** thinking and no-think.
- ○ **Volume:** a 24K → 102K scaling check before 1.2M (short data gave +0.088 τ for AMB).

### B2. Storage, memory, compute
- ✓ **Hidden-state store size:**
  - Raw 6-layer bf16 = 49 KB per token; a 102K thinking store ≈ 27 TB, against 24 TB free on shared /workspace.
  - ○ Projected store (16 KB per token, ≈ 8.8 TB), which needs a bit-identity check vs raw.
- ✓ **The 8,192-token limit is hard-coded** (`hidden_states.sequence_length`, `token_budget`,
  `ood_set.CONTEXT_LENGTH`, `study_inputs`). ○ It must be lifted.
- ✓ **Long-row memory:**
  - Out of memory with two target models on one GPU (WINPROBE MLP run).
  - Dense T×T masks in UltraBERT SDPA.
  - Host RAM up to ≈ 950 GiB for 8 trainers (`AMB_RANK`).
- ✓ **Shared hardware:**
  - Only GPUs 4–7 (plus 3) for this work; another user's process on GPU 0.
  - The full-data AMB run is on the other box.
  - Store writes go to BeeGFS.

### B3. Evaluation sets
- ○ **Held-out long eval:** Nemotron long eval with the same > 4K rule; NEWMIX val / test thinking answers (600 + 600).
- ○ **Out of distribution:** OOD v4 (1,010 prompts; AIME25 / MATH-500 / LiveCodeBench give the long tail) with
  thinking. Plus other domains, other prompt sources, and both thinking and no-think.
- ○ **Short-answer regression check:** short and no-think answers must not get worse.
- ✓ **Fixed answers:** eval answers are generated once by the target and scored teacher-forced, the same rows for
  every method.

### B4. Metric and protocol
- ✓ **τ(t) by 1K-position bins:** gain g(t) = τ_method − τ_base; area under gain AUG(T) at 4K / 8K / 16K / 32K.
- ✓ **Survivorship:**
  - Pooled vs the fixed set of rows longer than T.
  - Bins under 50 rows greyed.
  - Target confidence as a control.
- ○ **Reference rows:** base, static short, static long, AMB short at P = 0, TTS (the bar, to re-implement
  teacher-forced), AMB + TTS.
- ○ **Live check:** acceptance in a serving engine (teacher-forced τ is a proxy).
- ○ **Cost per token:** generator FLOPs, per-request state, latency, against TTS's backward + optimizer step.

### B5. Rigor and statistics
- ✓ **Paired stratified bootstrap over rows; per-domain splits.**
- ✓ **Gates fixed in advance and post-hoc checks labelled** (WINPROBE whitening).
- ○ **Seeds:** single seed so far for every trained model; seed variance unknown.
- ○ **Dataset:** one per finding so far (Nemotron pilot for WINPROBE).

### B6. Infrastructure and process
- ✓ **Library versions:** transformers 5 (removed helpers, remote code).
- ✓ **Tokenizer round trips:** byte-exact text rebuild from Qwen tokens.
- ✓ **Provenance files, tests, Markdown working records, pages.**
- ✓ **Tracking:** W&B and HF used for runs only, through env; no secrets in files.
- ○ **Orchestration:** for generation → store → training → eval at long lengths, including restarts after
  preemption or out-of-memory.
