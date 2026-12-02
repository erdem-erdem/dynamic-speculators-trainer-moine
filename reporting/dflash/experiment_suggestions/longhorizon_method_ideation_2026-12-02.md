# Long-horizon drift: method ideation (2026-12-02)

> Brainstorm, not a plan. Facts are marked [m] (measured, with source); everything else is reasoning or a proposal.
> Context: `dflash_port/longhorizon/` (PLAN, PROGRESS), page https://claude.ai/artifact/N4C4f1pRH7sj56JaNfpw4e.

## 0. What we know (the constraints any method must respect)

1. **The base drafter drifts on long reasoning, and the cause is the drafter.** [m, drift check] On 116 rows with ≥ 16K
   tokens of reasoning, teacher-forced τ goes 5.00 (2–3K) → 2.84 (15–16K). Over the same span the target's top-1
   probability rises 0.857 → 0.910. Within rows, after 2K: −0.139 τ per 1K tokens [−0.159, −0.118].
2. **Every trace has a warm-up.** [m] τ is lowest in the first 1K tokens of reasoning (3.4–3.7) and peaks at 2–3K. The
   final answer after `</think>` is easy (4.93 vs 3.85).
3. **Our generators have so far been domain routers.** [m, AMB.md, GENDIAG.md] At 4K no-think, AMB's gain over static
   is domain routing, with no detectable per-prompt part at 102K. The prompt summary carries ≈ 1 % reproducible
   row-specific gradient, because the drafter already reads the prompt. **This is the risk to design against:** a
   generator that only ever sees "where am I" information will at best learn a schedule, which a static or
   position-conditioned LoRA could also learn.
4. **TTS gets its signal from feedback, not from the state.** [TTS paper] Each step uses the verifier's distribution on
   the tokens just verified, i.e. *the drafter's own recent errors*. Our generator never sees an error signal.
   **That is the single biggest gap between the two methods.**
5. **Long rows give many training windows.** [m] NEWMIX thinking has ≈ 5.1K tokens per row on average (Nemotron ≈ 7.8K).
   24K thinking rows ≈ 122M tokens, the same order as the whole 102K no-think corpus (124M).
6. **DFlash specifics.** The context path is `hidden_norm(fc(aux states))` followed by k/v projections. AMB adapts q/k/v/o,
   so a refresh makes the cached context K/V stale unless q/o-only or the cache is recomputed. Block size is 16.
   The code already supports sliding-window attention masks (`core.py:103`).

## 1. Why does it drift? Hypotheses decide the method

| # | Hypothesis | Predicts | Cheap test | If true, the natural fix |
|---|---|---|---|---|
| H1 | **Long-context dilution / length extrapolation**: the drafter was trained on short contexts and its attention spreads over 10–30K keys | τ recovers at late positions when the drafter's context is cut to the last W tokens | **D1** below, ≈ 10 min | Sliding-window drafter; generator modulates attention (q/k scale) or picks W. This one may not need a generator at all |
| H2 | **Style shift**: late reasoning ("wait, let me re-check…", re-derivations, case enumeration) is a regime the drafter never saw | Errors concentrate on tokens with a particular style; a static LoRA trained on thinking data fixes most of it | **D5** static-long | Mostly a data fix (static long LoRA). The generator adds routing per phase |
| H3 | **Per-trace content**: each trace develops its own vocabulary (variable names, a lemma, repeated sub-expressions), which the target copies and the drafter does not | Late tokens are often copies of earlier context, and drafter misses are on copyable tokens | **D3** copy-rate by position | Something that *writes the trace's specifics into the drafter*: fast weights, refreshed LoRA, or retrieval/lookup |
| H4 | **Input-statistics drift**: the target's hidden-state statistics (norms, outlier dims) change with position, so `fc` sees off-distribution inputs | Hidden-state norm / outlier stats trend with position; adapting `fc` / `hidden_norm` recovers τ | **D4** stats by position | An input-side adapter (fc / norm scale) from the generator: tiny and cheap, and it does not invalidate the K/V cache in the same way |

The target getting *more* confident while τ falls fits H1, H3 and H4 better than H2. These are not exclusive.
**Only H3, and partly H2, need per-request adaptation.** That is where a generator (or TTS) can beat a fixed
remedy. So the first block of work should measure H1–H4 before committing to a method.

## 2. The method design space

**Q1. What does the generator read? (its input / context)**

| Input | Cost at serving | Information | Comment |
|---|---|---|---|
| a. Prompt last-token state (today) | free | prompt | Shown to be ≈ domain only |
| b. State at the refresh point c (last token) | free | "where am I now" | Same type as (a); risks being redundant again |
| c. **Window summary**: attention/Perceiver pooling over the target states of the last W tokens (W = 256–2K) | small (states exist) | the trace's recent content | Needed for H3: specifics live in many tokens, not one |
| d. **Feedback features**: acceptance history, per-slot accept rates, target-vs-draft KL or top-1 mismatch on recently verified blocks, the drafter's own hidden states on failed blocks | free (verification computes target logits anyway) | *where the drafter is failing now* | The TTS signal without backprop. **Most promising new input** |
| e. **Gradient sketch in the core subspace**: G_M = Bᵀ (∂L/∂W) Aᵀ, an r×r matrix per module | one drafter backward (as TTS) | exact local descent direction | Breaks "no backprop", but with a learned step instead of SGD. A hybrid variant |
| f. Phase / position features: position, tokens since refresh, inside or after `</think>` | free | schedule | Cheap. Captures H1/H2 schedules; without it the generator must infer them |

**Q2. What does it output?**
- Full core M (AMB, today); ΔM, an *increment* on the previous M (makes it recurrent); a low-rank or diagonal M.
- **Mixture weights over a bank of K static LoRAs** (K = 8–32). Serving-friendly, since the experts stay resident and
  only K scalars change per refresh. Interpretable: which expert per phase.
- **Input-side corrections:** a scale/shift on `fc` output or `hidden_norm` (H4), or an attention temperature or window
  per layer (H1).
- **q/o-only adapters**, so a refresh never touches the cached context K/V (TTS adapts q/o + MLP for the same reason).

**Q3. When does it update?**
- Fixed period P ∈ {256, 512, 1024, 2048} (the user's matrix).
- **Event-triggered:** refresh when the rolling accept rate drops by δ, or at phase boundaries (`</think>`, code fences).
  Fewer refreshes, aimed at where they matter.
- **Every round, with a small recurrent update.** The generator becomes a *learned optimizer*, the amortized version of
  TTS's per-round SGD.
- Blending: hard switch vs EMA (M ← (1−β)M + β·M_new), to avoid a regression right after a refresh.

**Q4. What is it trained to do?**
- **Cut-point objective:** condition on the context up to c, put the loss on the window [c, c+P). This is the
  stateless refresh.
- **Unrolled / meta objective:** run the generator recurrently over a long trace (truncated BPTT over K refreshes); the
  loss is on the *next* window after each update. It learns to anticipate, not to fit the past.
- **Imitation of TTS:** run TTS offline on long traces, record its M_t trajectory (projected into the A/B subspace),
  then train the generator to predict a good update directly. This gives cheap supervised labels for "what update
  helps here".
- **Imitation of an oracle:** fit a per-window M* by many gradient steps on window k+1 (the future) and train the
  generator to predict M* from the information available at k. This is an upper bound, and also labels.
- Position-weighted loss: more weight on late positions, which is where the area-under-the-gain metric is earned.

## 3. Candidate methods (concrete; roughly in order of risk)

**M0. Fixed remedies, the bar every generator must beat (no generator).**
- Sliding-window drafter context (H1).
- Static LoRA trained on thinking data (H2).
- Static LoRA conditioned on a position bucket: K static LoRAs, one per position band. This is the "schedule" baseline.
- If any of these closes most of the gap, the generator's job shrinks to the residual, and we should know that
  before building.

**M1. Refresh generator (the user's matrix as written).** AMB, M = G(window summary at c, phase features), refreshed
every P tokens; cut-point training; q/o-only and q/k/v/o variants. **Strength:** simple, fits the matrix, no backprop.
**Risk:** fact 3. If the window summary is redundant with the drafter's own attention, it degenerates to a schedule.
Its reading controls per window will tell.

**M2. Feedback-conditioned generator ("amortized TTS"). Recommended core idea.** Input = window summary + **feedback
features** (Q1-d) from the last N verified blocks: per-slot accept, KL / top-1 mismatch, plus the target and drafter
hidden states at the mismatch positions. Output = ΔM (recurrent) or M. Trained unrolled (Q4) so each update reduces
the *next* window's loss.
- **Why it can beat TTS:** TTS takes one SGD step (lr 1e-4) along the gradient of the *past* round's loss. A learned
  update can take a large, well-aimed step toward what helps *next*, trained across millions of windows, which are
  the regularities TTS rediscovers per request.
- **Why it can beat M1:** it sees the drafter's errors, i.e. the information TTS uses and the prompt summary lacks.
  This directly addresses the GENDIAG finding that the state alone is redundant.
- **No backprop at serving:** the feedback features are already computed by verification.

**M3. Fast weights / closed-form test-time update (forward-only TTS).** At each verified block, write the context into
the adapter with a delta rule: M ← M + η·φ(k_t)·(v*_t − v̂_t)ᵀ in the r-dimensional A/B space, where v* is what the
target implies and v̂ is what the drafter produced. This is a *linear* TTS step with no backward pass (as TTT-linear
and DeltaNet do). The learnable parts are the projections φ and the step η (a small generator); everything else is
closed-form.
- **Strength:** continuous adaptation at almost zero cost, and it naturally captures H3 (trace specifics).
- **Risk:** needs a sensible v* target. Candidates: the target's next-token embedding, or the target state the drafter
  failed to predict.

**M4. Generator init + TTS refine (hybrid; composability).** P = 0 generator LoRA at the start removes the cold start
and the warm-up dip (fact 2). TTS, or M3, then handles the long tail. This is a cheap way to show the two compose,
and it is honest if M2 does not beat TTS alone.

**M5. Mixture of static experts with a router (serving-first).** K static LoRAs (phase / domain / style experts) and a
tiny router reading feedback + state every P tokens. Cheapest to serve in vLLM: resident multi-LoRA, routing weights
only. It may already capture most of what M1 does, given fact 3.

**M6. Retrieval / lookup as a competitor, not our method.** If H3 dominates, n-gram / suffix lookup drafting over the
trace (prompt-lookup, suffix decoding) may recover late-position acceptance by itself. It belongs in the comparison
so the gain is attributed correctly. It could also become an input to M2 (copy candidates).

## 4. First experiments (diagnostics before the method). All teacher-forced on the existing thinking eval answers

All use the drift harness (`drift.py`, ≈ 2 min for 2,210 rows on 8 GPUs) unless noted.

| ID | What | Cost | Decides |
|---|---|---|---|
| D1 | **Context truncation:** drafter attends to the last W ∈ {1K, 2K, 4K, 8K} tokens only (sliding-window mask), τ(t) curves | code ≈ 1 h, run minutes | H1. If τ recovers, the "drift" is attention dilution, and M0 sliding window is the baseline to beat |
| D2 | **Existing adapters on long data:** static r64 and AMB r64 (short), P = 0, plus AMB short refreshed from the state at c | ≈ 0.5 day code (adapter path in the harness), run minutes | Does short training already help or hurt on long traces; first two cells of the user's matrix |
| D3 | **Copy analysis by position:** share of target tokens that complete an n-gram seen earlier in the trace; drafter miss rate on copyable vs novel tokens | CPU, 1 h | H3. Also how strong M6 is |
| D4 | **Input stats by position:** norms / outlier dims of the aux states and of the fc output, by position | 1 h | H4 |
| D5 | **Oracle per-window fit (upper bound):** on ≈ 100 long rows, fit M (AMB core, fixed A, B) or a static r16 LoRA on window k with many steps, evaluate on windows k+1 … k+8 | 1 day | How much any refresh can buy at most; how fast a fitted adapter goes stale (picks P); whether per-window beats one long static LoRA |
| D6 | **TTS teacher-forced re-implementation** on the same rows (r16 q/o + MLP, Adam 1e-4, stride 1 round and 256 tokens) | 1–2 days | The baseline curve on *our* data; also the source of M_t trajectories for Q4 imitation |
| D7 | **Feedback-predictiveness probe:** does the recent-window error signal predict the next window's errors better than the state does? Linear probe: from (state at c) vs (state + feedback features), predict next-window per-slot accept | 0.5 day | Whether M2's extra input carries usable information. A fast go/no-go for the recommended direction |

D1, D3 and D4 take hours and could change the whole method choice, so they go first. D5 and D7 decide between
M1 / M2 / M3. D6 is needed anyway as the baseline.

## 5. Data questions (secondary to the method, but open)

- **Which thinking data?** NEWMIX thinking: median 2.7K, long rows in math / formal / science. Nemotron thinking:
  median 4.9K, more than half of code and math above 8K. For long-horizon training, Nemotron-style math and code give
  more long windows per row. A mix with domain balance by *tokens beyond 4K* rather than by rows is worth considering.
- **How much?** By tokens, 24K thinking rows ≈ the whole 102K no-think corpus. Proposal: 24K thinking rows first
  (≈ 4 h of generation on 8 GPUs). Scale to 102K only if the 24K → 102K step pays, as it did for AMB on short data
  (+0.088 τ).
- **Both modes:** serving sees thinking on and off. Training on a mix keeps short-answer quality. Measure both (the
  no-think test set exists).
- **Positive control** (GENDIAG asked for one): synthetic long traces with planted per-trace regularities, such as a
  made-up variable vocabulary repeated through the trace. Per-window adaptation provably helps there, which separates
  "nothing to learn" from "the generator cannot learn it".
- **Agentic / multi-turn:** TTS's largest gain (+86 % at turn 15) is multi-turn. A later dataset: multi-turn
  self-continuations, or tool-use traces.

## 6. How we would beat TTS (sharper than the first list)

- **Anticipate instead of react:** TTS fits the round just verified; a trained generator can be optimised for the
  *next* window (Q4 unrolled). At regime changes, such as reasoning → answer or switching sub-problems, TTS is stale
  by construction, while a phase-aware generator is not.
- **Large, directed steps:** one SGD step at lr 1e-4 moves little per round, which is why TTS's gain only becomes large
  after 10–20K tokens (+15 % in the first 10K). A learned update can move a lot from the first refresh. The warm-up
  dip (fact 2) is exactly where TTS is weakest.
- **Shared knowledge:** what TTS relearns in every request (thinking style, domain idioms) is learned once.
- **Cost:** one generator forward per refresh, against a backward + Adam per round. Per-request state is r² per
  module, against a LoRA plus 2× optimizer moments.
- **Stability:** a bounded output distribution vs an online SGD that can overfit a loop or diverge. Worth measuring:
  TTS on looping traces (0.5 % of rows) and around `</think>`.
- **The honest framing if M2 loses to TTS on the very long tail:** M4 (generator init + TTS) shows the two are
  complementary. The generator wins on short and medium answers (most requests: median 2.7K) and on cost.

## 7. Suggested order

1. D1, D3, D4 (hours) → we know whether this is dilution, copying, input drift or style.
2. D2 + D7 (≈ 1 day) → existing short adapters on long traces; does feedback carry usable signal.
3. D5 + D6 (≈ 2–3 days) → upper bound, staleness curve (sets P), and the TTS baseline curve on our data.
4. Pick among M1 / M2 / M3 (+ M0 baselines) with those numbers. Train on 24K thinking rows first. The user's matrix
   becomes {short, long} × P for the chosen method, with M0 and TTS rows beside it.
