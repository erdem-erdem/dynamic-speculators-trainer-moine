# Long-horizon drift: how should the generator work? (ideation, 2026-12-02, rev. 2)

> Brainstorm, not a plan. **Given (user):** the method is a generator: no backprop at test time and no test-time
> learning. TTS (arXiv 2605.09329) is not part of our method. It is the result to surpass, and it is re-implemented
> only as a test baseline. The open question is **how to formulate and use the generator.** [m] = measured, with
> source; everything else is reasoning or a proposal.

## 0. What the results so far say about the formulation

1. **The drift is in the drafter, not in the text.** [m, drift check, 2,210 thinking eval answers] On the same 116
   rows with ≥ 16K tokens of reasoning, base τ goes 5.00 (2–3K) → 2.84 (15–16K), while the target's top-1 probability
   *rises* 0.857 → 0.910. Within rows, after 2K: −0.139 τ per 1K [−0.159, −0.118], with 86 % of rows declining.
   → There is a lot of acceptance to win back, and it is won back by changing the drafter, which is what a generator
   does.
2. **There is a warm-up dip.** [m] τ is 3.4–3.7 in the first 1K tokens of reasoning and peaks at 2–3K. → Part of the
   gain is available from token 0. A gradient-based method (TTS) cannot reach it, because it has no signal yet.
   A generator conditioned on the prompt can.
3. **A generator that reads only the state has learned routing so far.** [m, AMB.md, GENDIAG.md] At 4K no-think, AMB's
   gain over static is domain routing, with no detectable per-prompt part at 102K. The prompt summary holds ≈ 1 %
   reproducible row-specific gradient, because the drafter already reads the prompt. → **Formulation lesson:** give
   the generator information the drafter does not already have. Most promising are the drafter's own errors (what TTS
   exploits through its gradient) and a summary of far context the drafter cannot use well.
4. **TTS's signal is the verifier's distribution on just-verified tokens**, consumed by one SGD step that fits the *past*
   round. [TTS] Gains grow late (+15 % first 10K, +183 % at 20–30K). → To surpass it, the generator must use the same
   free signal *without a backward pass*, and use it better: anticipate the next window, take large steps early, and
   reuse what it learned across millions of traces.
5. **Mechanics** [repo]:
   - The DFlash context path is `hidden_norm(fc(aux))` → k/v; AMB adapts q/k/v/o.
   - `adapter.kv_lora_path: block` already exists: k/v are adapted on the draft block only, so the cached context K/V
     never goes stale when the adapter changes.
   - Verification already yields the target logits for every drafted slot.
   - Block size is 16.
6. **Data scale** [m]: thinking rows average ≈ 5.1K tokens (NEWMIX) and ≈ 7.8K (Nemotron). One long row yields
   dozens of training windows, so 24K thinking rows ≈ 122M tokens, about the whole 102K no-think corpus.

## 1. The problem, formulated three ways

Serving gives a stream: the prompt, then verified tokens with their target states and verification outcomes. Every so
often the generator G emits the drafter's adapter Δ_t, which is used until the next emission.

- **P-A. Conditional adapter (what Δ fits this context?).** Δ_t = G(I_t), trained so Δ_t minimises the drafter loss on
  the window after t. Stateless; each refresh is independent. Today's AMB is the special case where I = prompt and
  there is one refresh.
- **P-B. Amortized adaptation / learned update rule (how should Δ change, given what just happened?).**
  Δ_t = Δ_{t−1} + U(Δ_{t−1}, I_t, e_t), where e_t is the drafter's recent *error signal* (forward-only). The generator
  is a learned optimizer that is never run with backprop at serving. It is trained (meta-learned) offline so that each
  update reduces the *next* window's loss. **This is the formulation that competes with TTS head-on:** same
  information, a learned step instead of an SGD step, aimed at the future instead of the past.
- **P-C. Context → weights (memory).** The generator turns the far context into weights: Δ_t = G(compress(context <
  t − W)). The drafter attends only to the recent W tokens and gets the rest through the adapter. If drift comes from
  the drafter failing on long contexts (dilution / extrapolation), this removes the cause instead of patching
  symptoms. It also makes drafting cheaper at 30K context.

The three are not exclusive. A strong design is likely P-A for the start (cold start, warm-up), with P-B or P-C for
the long tail.

## 2. Design axes of the generator

**What it reads (its context):**

| Input | Info the drafter lacks? | Serving cost |
|---|---|---|
| Prompt last-token state (AMB today) | little (fact 3) | free |
| Target state at the refresh point | little (the drafter attends to it) | free |
| **Pooled window of target states** (Perceiver / attention pooling over the last W = 256–2K, or multi-scale: prompt + far + recent) | the far context in compressed form (P-C) | small |
| **Verification feedback** on the last N blocks: per-slot accept, target-vs-draft KL, the target's top-k at missed slots, the drafter's hidden state at missed slots | **yes: where and how the drafter is wrong now** | free (verification already ran) |
| **Error projected into hidden space, no backprop:** e_h = W_lmᵀ (p_draft − p_target) at missed slots, paired with the drafter's inputs x to the adapted layers. Gives pairs (x, e_h) whose outer products are what a gradient is built from | **the gradient's ingredients, forward-only** | one matmul per missed slot |
| Phase and position: tokens so far, since the last refresh, inside or after `</think>` | schedule only | free |

**What it writes:**
- the full AMB core M (64×64 per module);
- an increment ΔM (makes it recurrent, P-B);
- **rank-1 writes per verified block:** M += u vᵀ in core space (fast-weight form, P-B/P-C; delta rule; no backprop by
  construction);
- coefficients over a learned bank of K adapters (smooth, serving-friendly);
- an input-side correction (scale on `fc` / `hidden_norm`);
- the refresh gate itself (when to update, and how much to blend).

**When it acts:**
- fixed period P ∈ {0, 256, 512, 1024} (the user's matrix);
- event-triggered (a learned gate, or an acceptance drop, or `</think>`);
- every verified block, with cheap writes (fast-weight form);
- old and new combined by a hard switch or a learned blend.

**Where the adapter goes:**
- q/k/v/o everywhere (today);
- **`kv_lora_path: block`**: a refresh never invalidates the cached context K/V, so serving has no recompute;
- q/o only.

**What it is trained on:**
- **cut-point:** condition at c, loss on [c, c+P);
- **unrolled:** a recurrent G over K refreshes of one trace, truncated BPTT, loss on each next window. This is required
  for P-B, because e_t must come from the drafter *with the current adapter*, so training has to be on-policy over the
  adapter sequence. It is still teacher-forced on target tokens, which is exact because speculative decoding never
  changes the target's tokens;
- **loss weighting:** position-weighted, in line with the area-under-gain metric, and/or a differentiable τ surrogate
  (Σ_k Π_{j≤k} p_accept,j) instead of plain KL;
- **oracle imitation:** an auxiliary target M*_k fitted offline (many steps) on window k+1. This gives the generator a
  dense, supervised target to bootstrap from.

## 3. Candidate generator designs

Each combines the axes above. All are forward-only at serving.

**G1. Refresh generator on a window summary (P-A).**
- **Formulation:** M_t = G(prompt state, pooled window of the last W target states, phase), refreshed every P tokens.
- **Training:** cut-point objective, on `kv_lora_path: block`.
- **Role:** this is the user's matrix as written, with a richer context than one token.
- **Wins over TTS:** no cold start; covers the warm-up dip; cost.
- **Risk:** fact 3. The window summary may again be redundant with the drafter's own attention, and the generator
  learns a schedule.
- **Kill test:** reading controls per window. Own window vs another row's window at the same position.

**G2. Error-conditioned generator: amortized TTS (P-B). Recommended core.**
- **Formulation:** M_t = M_{t−1} + U(window summary, feedback e_t, M_{t−1}), refreshed every P tokens.
- **Inputs:** e_t includes the forward-only error projections (x, e_h) from the last N verified blocks.
- **Training:** unrolled over long traces, loss on each next window. Initialisation M_0 = G1's prompt output, so there
  is no cold start.
- **Why it can surpass TTS:**
  - it sees the same error information TTS's gradient is built from;
  - it learns the step: size and direction, across millions of traces;
  - it targets the next window, not the past one;
  - it acts from the first refresh, where one SGD step at lr 1e-4 barely moves.
- **Risk:** unrolled training cost and stability. Whether the feedback carries signal beyond the state (testable
  cheaply, F3 below).

**G3. Fast-weight writer: continuous, closed-form (P-B/P-C).**
- **Formulation:** after every verified block, M ← λ·M + Σ_slots φ(x)·ψ(e_h)ᵀ in the r-dim core space (a delta rule).
- **Learned parts:** small maps φ, ψ, the decay λ, and a gate deciding when to write. The generator is these learned
  writers, plus a G1-style M_0 from the prompt.
- **Character:** adaptation at every block at near-zero cost, a "linear TTS without backprop" (TTT-linear / DeltaNet
  family).
- **Strength:** naturally captures per-trace specifics (vocabulary, repeated sub-expressions).
- **Risk:** the delta-rule target must be well chosen; the maps can be learned end to end with unrolled training.

**G4. Context-to-weights generator (P-C).**
- **Formulation:** a sliding-window drafter (attends to the last W tokens).
- **The generator:** compresses everything before t − W into M_t, refreshed every P tokens.
- **Variant:** combine with G2 feedback.
- **When it is the right formulation:** if truncating the drafter's context (F1) shows that long context *hurts*.
  Then the far context belongs in the weights, and the generator turns the long horizon from a problem into the
  generator's input.
- **Bonus:** the drafter's attention cost is bounded at 30K+ tokens.

**G5. Two-timescale router–corrector.**
- **Slow part:** from the prompt (domain / task routing, what AMB already does well, fact 3).
- **Fast part:** a low-dimensional output (K mixture coefficients over jointly trained adapters, plus a scale) updated
  from feedback every P tokens.
- **Strengths:** the most serving-friendly option, since the adapters stay resident in vLLM and only K scalars change;
  also the most interpretable (which expert per phase).
- **Risk:** low-dimensional, so it may cap the gain. A good fallback if G2/G3 are hard to serve.

## 4. Experiments that choose the formulation (all forward-only, teacher-forced, on the thinking eval answers)

| ID | Question | Method | Cost | Chooses between |
|---|---|---|---|---|
| F1 | Does long context hurt the drafter? | τ(t) with the drafter's context truncated to the last W ∈ {1K, 2K, 4K, 8K} (sliding-window mask, already supported) | hours | G4 (if truncation recovers τ, far context belongs in weights) vs G1–G3 |
| F2 | Is the per-trace signal copy-like? | share of late tokens that complete an n-gram seen earlier in the trace; drafter miss rate on copyable vs novel tokens | CPU, hours | G3 (fast weights shine on per-trace specifics) |
| F3 | **Does feedback predict the next window's errors beyond the state?** | probe: from (state at c) vs (state + feedback of the last N blocks), predict the next window's per-slot accept and the direction of the oracle update | 0.5 day | **go / no-go for G2 and G3, the core claim** |
| F4 | How much can any refresh buy, and how fast does it go stale? | oracle M* fitted on window k (fixed A, B), scored on windows k+1 … k+8, against the P = 0 generator and a static long LoRA | 1 day | sets P and the blend; the upper bound for every design |
| F5 | Where do existing generators stand on long traces? | AMB r64 / static r64 (short-trained), P = 0, and AMB refreshed from the state at c | 0.5 day | first cells of the user's matrix; is retraining on long data necessary |
| T | **The bar to surpass** | TTS re-implemented teacher-forced (r16, q/o + MLP, Adam 1e-4, stride 1 round and 256 tokens) | 1–2 days | the TTS curve on our data; not part of our method |

F1–F3 decide *which* generator. F4 sets *how* it is used (period, blend). T gives the target curve.

## 5. Matrix, reread for the chosen design

The user's matrix (training method {short, long} × refresh period {0, 256, 512, 1024}, cells = area under
τ_gen(t) − τ_base(t) up to horizon T) stays the outcome table:

- **short:** today's AMB r64, trained on 4K no-think (exists).
- **long:** the chosen design (G1–G4), trained on thinking traces.

Columns are the refresh period, and for G3 the write period. Beside it go a TTS row (the bar) and the base drafter
(zero). The headline compares cells with the TTS row at T = 8K, 16K and 32K, plus cost per token (generator FLOPs and
per-request state, against a backward + Adam per round).

## 6. Data (secondary; open)

- **Volume:** start with 24K thinking rows (≈ 4 h generation on 8 GPUs; ≈ 122M tokens ≈ the 102K no-think corpus by
  tokens). Scale to 102K if the 24K → 102K step pays, as it did for AMB on short data (+0.088 τ).
- **Source:** NEWMIX gives domain coverage (median 2.7K). Nemotron-style math and code give more long windows per row
  (median 4.9K, more than half above 8K). Balance by tokens beyond 4K rather than by rows.
- **Both serving modes:** mix thinking and no-think so short-answer quality is kept; evaluate both.
- **Positive control for the generator** (GENDIAG asked for one): long synthetic traces with planted per-trace
  regularities. They prove the design *can* use per-trace information before we read its real-data numbers.
