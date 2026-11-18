# Future direction: refreshing the generated LoRA during long generations

> **Status: future research direction, not scheduled.** User 2026-11-18: store for later; only after the generator has a
> meaningful, reading-verified win over the static LoRA. Brainstorm only. Nothing here was measured. Claims are reasoning
> unless marked [repo].

## Idea

Today the generator makes one LoRA per request, from the prompt summary. Instead, every X generated tokens
(e.g. X = 1024), make a new LoRA from **prompt + the last X generated tokens**, and use it for the next X tokens.

## Why it could beat a single LoRA made at the start

- **The response so far is a better signal than the prompt.** The tokens generated so far were verified by the target, so
  they are ground truth for what the target is doing now. [repo] ANALYSIS24K / GENDIAG: the prompt is largely redundant
  for the drafter (it attends to it directly), and only ≈ 1% of the per-row gradient is reproducible and row-specific.
  Signal about the *current phase* of a long answer (reasoning → code → explanation → summary; language switches; tables
  or JSON) is not in the prompt at all.
- **Long generations drift.** Thinking traces, multi-part answers and agentic outputs change regime within one request.
  A single LoRA fitted to the prompt has to average over the regimes.
- **Free feedback.** During decoding we observe accept/miss per block. A rolling acceptance profile is a cheap extra
  condition that tells the generator where the drafter is failing right now.
- **More training pairs per row.** Conditioning on (prompt + prefix up to t) and training on the window after t gives many
  (condition, target) pairs per row from random cut points. That is a data augmentation that could also reduce the
  memorization seen at small data (GENDIAG: 4K generator).

## Why it may not pay off

- If the per-window signal is as redundant as the per-prompt signal (the drafter already sees the recent context), a
  refresh adds nothing. This must be measured offline first (below).
- Cost per refresh: one generator forward (cheap; the summary comes from target hidden states already computed), plus
  swapping the adapter.
- **Drafter KV cache:** in DFlash the same `k_proj` / `v_proj` serve the context path and the block path [repo:
  `models/dflash/model_definitions.py:116-119`]. Changing the LoRA on k/v makes the drafter's cached context K/V stale.
  Options: (a) recompute the drafter context KV (a drafter prefill over the whole context, O(context) every refresh);
  (b) keep the stale KV (approximation; measure the loss); (c) adapt only q/o and the block-path K/V, never the context
  path [repo: D1 found no measurable difference between K/V paths at 4K], so refreshes never touch the cache.
- Serving: per-request adapters that change mid-request need adapter churn in vLLM's multi-LoRA path. The core design
  ΔW = B·M(x)·A makes this cheap: only the r×r core M changes, with A, B fixed and resident.

## How to test it before building anything (offline, teacher-forced)

1. **Upper bound (fitted per window):** for each long row, fit a LoRA (or a core M) on window k, score τ on window k+1. Compare
   with the prompt-fitted LoRA scored on the same window k+1. If the per-window fit doesn't beat the prompt fit on later
   windows, stop.
2. **Amortized:** train the generator on random cut points (condition = prompt + last X tokens; loss on the next window).
   Evaluate τ per window position: LoRA from the prompt vs LoRA refreshed at each window, vs static, vs the twin.
3. **Reading controls per window:** own window LoRA vs a LoRA from another row's window at the same position, vs one from
   the same row's earlier window (does recency matter?).
4. **Sweep X** (256 / 1024 / 4096) and the trigger: fixed interval vs "refresh when rolling acceptance drops by δ".

## Speedup reasoning

Speedup tracks τ roughly linearly at fixed drafter cost. A refresh costs one generator forward per X tokens (negligible at
X ≥ 256) plus, for option (a), one drafter prefill. The gain only applies to windows after the first refresh, so it
matters for long outputs (≥ 2K tokens: thinking mode, long code, reports). Data with long responses is needed:
Qwen3-8B thinking-mode traces, long code generation, multi-turn agent logs.

## Variants to consider later

- EMA or gated blend between the previous and the new LoRA instead of a hard switch.
- Condition on the accept/miss history as well as the tokens.
- Generator conditioned on the target's hidden states at the last N positions (Perceiver over the window, Doc-to-LoRA style)
  rather than the last-token summary.
- Related: online speculative decoding (Liu et al. 2023) updates the drafter by gradient steps from target feedback;
  this direction amortizes such updates into one generator forward.

## Prerequisite

A generator setup that beats the static LoRA *and* passes the reading controls (own > same-category swap, own > twin)
on the chosen domain. Without that, a refresh would only re-emit the same static LoRA.
