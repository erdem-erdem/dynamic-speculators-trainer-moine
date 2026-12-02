# LONGHORIZON: a generator against long-horizon drift (plan)

> Started 2026-12-02. Working record: this file (plan), `PROGRESS.md` (dated log), `TODO.md`. Report after runs:
> `reporting/dflash/LONGHORIZON.md`. Nothing is trained until the user gives the go; the length pilot (§3) is done.
> The `@PILOT` markers are filled from `output/dflash-lora/longhorizon/pilot/summary.json`.

## 1. Question

Drafters drift away from the target over long generations: acceptance falls as the output grows (TTS paper, Fig. 2/5:
DFlash on Qwen3 loses most of its acceptance length after 10K tokens of thinking). Test-Time Speculation (TTS,
arXiv 2605.09329) fixes this by training a rank-16 LoRA on the drafter during decoding, one gradient step per
verification round. **We test whether our generator, which emits a LoRA in one forward pass from target hidden states
and can re-emit it every P tokens, closes the same gap without test-time training.**

### Problems with TTS (paper facts marked [TTS]; the rest is our reading)

1. **Backprop at test time.** [TTS] a backward pass plus an Adam step per round (stride S = 1), on a side CUDA stream with
   a CPU barrier for CUDA-graph replay. Serving needs differentiable kernels in the drafter path, so fused or quantized
   drafter kernels cannot be used as-is.
2. **Cold start.** [TTS] Every request starts from the pretrained drafter (LoRA B = 0). The gain is +15 % over the first
   10K tokens and +183 % over tokens 20–30K (AIME24). Short and medium answers barely benefit.
3. **Integration.** [TTS] Only SGLang is implemented; vLLM is mentioned only for multi-LoRA serving. Per-request
   optimizer state has to live inside the engine.
4. **Rank 16 only.** [TTS] There is no rank ablation, so r = 16 is a fixed choice and not shown to be the best one.
5. **Stride trade-off.** [TTS] S = 1 gives the best acceptance length (AL) but only 1.45× throughput; S = 5 gives 1.54×
   at lower AL (Qwen3.5-122B). The extra acceptance is partly paid back in update time.
6. **Per-request memory grows with batch size.** [TTS] r16 LoRA: 28.6 MB per request per GPU, 1.83 GB at BS 64, plus
   Adam moments and activations for the backward pass.
7. **Learns from one request only.** Nothing carries over across requests. Every request pays the warm-up again, and
   there is no knowledge of domain or task.
8. **No guarantee.** An online SGD step on the last round can overfit the most recent tokens or be destabilised by a
   regime change (thinking → answer). Nothing bounds the adapter. [TTS] Only the latest round's signal is used.
9. **Throughput and latency depend on timing.** Updates run asynchronously, so the speed-up varies run to run, which
   makes capacity planning harder. [TTS] The authors name an unfused update and a fixed, non-adaptive stride as the
   remaining bottlenecks.
10. **Supervision needs the verifier distribution** (KL to p) at each round. It is available, but it has to be kept
    per request.

### Why a generator should do better

- **No cold start:** the first LoRA comes from the prompt (P = 0 already beats static at 4K: AMB r64 +0.082 τ on NEWMIX
  test, `AMB_RANK.md`).
- **Forward only, no test-time learning:** one generator forward per refresh, with no optimizer state. The per-request
  state is tiny: AMB's dynamic part is one 64×64 core M per module, 20 × 4,096 = 82K numbers, against TTS's 2.0M
  LoRA parameters plus Adam moments.
- **Fits real serving:** A and B stay fixed and resident; only M changes per request or refresh. This is a batched
  r×r bmm between two shared LoRA factors (punica-style), compatible with CUDA graphs. A vLLM path is planned (§9).
- **Amortised over millions of rows:** a learned map from state to adapter, trained on the full distribution, instead
  of SGD on one request. The bet ("better adaptation than backprop") is that the generator learns which direction to
  move from many requests, while TTS gets a single noisy gradient.
- **Bounded and deterministic:** adapters stay inside the distribution the generator was trained on.
- **Free signal:** the condition is the target's own hidden state at the refresh point, which the verifier has already
  computed.
- **Composable:** a generated LoRA can initialise TTS (a matrix row, §6), so the two are not mutually exclusive.

## 2. What we have (measured)

| Item | State |
|---|---|
| Target / drafter | Qwen3-8B @ b968826d; z-lab Qwen3-8B-DFlash-b16 @ 9b41424b (5 layers, block 16, aux layers 2/10/18/26/34) |
| Prompts | v4 pool: 1,195,092 train + 18,000 validation + 18,000 test, 6 domains (`new_training_resources/`) |
| No-think responses | `n0002-full`: 1,200,192 rows, r0001 sampling (T 0.7 / top-p 0.8 / top-k 20), cap 4,096. **Median 702 tokens, p99 4,096 for math / formal; 2.6 % hit the cap.** Histograms: `output/dflash-lora/longhorizon/lengths/`. 1.2M took ≈ 14.5 h on 2 H100s (≈ 10K output tok/s per GPU) |
| Short generator (baseline "short") | AMB r64, NEWMIX 102K, 3 ep: test τ 6.218 (static r64 6.137). AMB r256/r512: 6.264/6.272. Checkpoints on HF |
| Full-data AMB (1.2M, online) | running on **another box** (shared /workspace), update ≈ 99K / 199K on 2026-12-02 09:37, ETA ≈ 3 days. This box is free |
| Evaluation | teacher-forced τ on stored target answers, at sampled anchors (512 per 8,192 tokens); NEWMIX test 600 rows, OOD v4 1,010 rows (1,024-token cap) |
| Limits to lift | 8,192-token context everywhere: `hidden_states.sequence_length`, `token_budget`, `ood_set.CONTEXT_LENGTH`, `study_inputs` |

## 3. Length pilot (done 2026-12-02, `scripts/dflash_port/longhorizon/think_pilot.{py,sh}`)

2,400 train prompts: 400 per domain, round-robin over sub-domains. Thinking on, with the recommended sampling
T 0.6 / top-p 0.95 / top-k 20 / min-p 0, and cap min(32,768, 40,960 − prompt). One vLLM server per GPU.

Data: `output/dflash-lora/longhorizon/pilot/` (responses, `lengths.parquet`, `summary.json`, vLLM provenance per
GPU). Histograms (log2 axis, no-think 1.2M vs thinking pilot): `output/dflash-lora/longhorizon/lengths/`.

| Domain | Median tokens (no-think → thinking) | p90 thinking | Median reasoning / answer | > 8K | > 16K | Capped at 32K | Loop |
|---|---|---:|---|---:|---:|---:|---:|
| math | 884 → **6,634** | 18,916 | 5,848 / 732 | 42 % | 14 % | 2.5 % | 0 % |
| formal | 878 → **4,810** | 15,061 | 4,142 / 728 | 28 % | 9 % | 3.8 % | 1.8 % |
| code | 564 → **4,410** | 10,358 | 3,678 / 676 | 19 % | 3 % | 0.2 % | 0.2 % |
| science | 822 → **2,965** | 12,971 | 2,263 / 752 | 20 % | 5 % | 0 % | 0 % |
| chat | 702 → **1,676** | 3,316 | 741 / 756 | 3 % | 1 % | 1.2 % | 1.0 % |
| roleplay | 301 → **1,015** | 1,759 | 501 / 463 | 0.2 % | 0.2 % | 0.2 % | 0.2 % |
| **all** | 702 → **2,706** (mean 5,081) | 11,972 | 2,057 / 687 | 19 % | 5.3 % | 1.3 % | 0.5 % |

- **Reasoning is all of the growth.** The answer after `</think>` stays ≈ 700 tokens in every domain, so long-horizon
  rows mean long reasoning traces. 98.9 % of the traces close `</think>`.
- **Long rows are concentrated in math, formal (Lean: median 10,980), science (physics: 11,036), and code.** Chat and
  roleplay barely pass 4K, so late position bins are dominated by math and formal (the survivorship point in §4).
- **Throughput:** 12.19M generated tokens in 706–912 s per GPU, including a cold start of 12 min while 8 servers
  imported at once. While saturated, 2,060–4,120 tokens/s per GPU (median ≈ 2,500), against ≈ 10K tokens/s for
  no-think. Long contexts are bound by the KV cache: 45–95 sequences fit, there were ≈ 230 preemptions per server
  under a 300-request burst, and production runs will cap client concurrency at ≈ 96 per server.
- **Estimates at 2,400 tokens/s per GPU (8 GPUs ≈ 69M tokens/h):**

  | Set | Rows | Generated tokens (est.) | 8 × H100 |
  |---|---:|---:|---:|
  | Eval: NEWMIX val + test, OOD v4 | 2,210 | ≈ 11M | ≈ 30 min incl. start-up and the 32K tail |
  | Train prompts of n0001 (17,850 / domain) | 107,100 | ≈ 0.54B | **≈ 8 h** (9 h on 7 GPUs) |
  | Whole v4 pool | 1.2M | ≈ 6.5B | **≈ 94 h ≈ 3.9 days** (75–108 h for 3.0–2.1K tok/s) |

  FP8 KV cache would roughly double concurrency, but it changes the target's sampling distribution, so it is not
  used for training data.

## 4. Metric

- **τ(t):** teacher-forced acceptance length of drafted blocks whose anchor lies in position bin t. Bins of 1,024
  tokens over response positions 0 … T, using the anchors the eval already samples. Only the logging by position is
  new.
- **Gain curve:** g(t) = τ_method(t) − τ_base(t) (base = untouched z-lab drafter). This is the "t_star − t_drafter" of
  the request, with τ* the adapted drafter.
- **Cell value = normalised area under g over the horizon T:** AUG(T) = (1/T) ∫₀ᵀ g(t) dt, as the mean over bins
  weighted by bin width. Reported at T = 4K, 8K, 16K, 32K.
- **Survivorship:** short answers drop out of later bins, and late bins are dominated by math and formal. Each curve
  is therefore shown twice: pooled over all rows alive at t, and on the fixed subset of rows longer than T (same rows
  in every bin). Bins with fewer than 50 rows are greyed out.
- **Statistics:** paired stratified bootstrap over rows, as in AMB_RANK (CIs on AUG differences between cells).
- **Not yet measured:** live acceptance length in serving (TTS reports live AL in SGLang). Teacher-forced τ is our proxy;
  §9 plans the live check.

## 5. Methods

**LoRA refreshing period P ∈ {0, 256, 512, 1024}** (user), plus 2,048 (brainstorm note). With P = 0 the LoRA is
generated once, from the prompt's last-token state, which is today's setup. With P > 0, at every position c = kP the
generator reads the target's hidden state at c (the same `condition: last` summary, taken at c instead of the prompt
end) and emits a new M that is used for tokens [c, c+P).

- **Drafter KV semantics:** AMB adapts k/v, and the DFlash context K/V are projections of the target context. After a
  refresh, serving either (a) recomputes the context K/V with the new LoRA, or (b) keeps the stale K/V. The eval
  implements both: (a) projects the whole context with the current adapter, and (b) projects each segment with the
  adapter that was active when it was decoded. (b) is the primary, serving-faithful setting. TTS avoids this issue by
  adapting q/o and the MLP only; we add a q/o-only long generator as an ablation if (a) and (b) differ by more than
  0.02 τ.

**Training method:**
- **short:** the existing AMB r64 NEWMIX-102K checkpoint, no retraining. Refreshing it is out of distribution for its
  condition, since it only ever saw prompt-end states. That is the point of the comparison.
- **long:** AMB r64, same recipe, trained on thinking answers with a **cut-point objective**. Per row, draw P from
  {0, 256, 512, 1024, 2048}, draw c uniformly among the multiples of P inside the answer (c = 0 for P = 0), condition on
  the state at c, and put the loss only on anchors in [c, c+P) (a 4,096-token window for P = 0). The drafter still sees
  the full context. One generator serves every P column, so the long row of the matrix is a single model.

**Reference rows** (same metric, same rows):

| Row | Why |
|---|---|
| base drafter | zero line |
| static r64 short (NEWMIX 102K, existing) | is it the generator or just "any LoRA"? |
| static r64 long (thinking data) | separates *long data* from *generator* |
| AMB r64 short, P = 0 | today's model on long answers |
| TTS r16 (re-implemented teacher-forced, windowed) | the baseline to beat; stride S ∈ {1 round, 256 tokens}; q/o + MLP r16, Adam lr 1e-4 (paper settings) |
| AMB long + TTS | composability (generator init, then TTS) |

## 6. Outcome matrix

| Training \ P | 0 | 256 | 512 | 1024 | (2048) |
|---|---|---|---|---|---|
| short (AMB r64 102K, existing) | AUG | AUG | AUG | AUG | AUG |
| long (AMB r64, thinking, cut-point) | AUG | AUG | AUG | AUG | AUG |

Each cell gives AUG(T) at T ∈ {8K, 16K, 32K}, the gain curve, per-domain splits, and a CI on the difference to the
P = 0 cell of the same row and to TTS. Splits: NEWMIX test (600 rows, thinking) and OOD v4 (1,010 rows, thinking,
32K cap; AIME25 / MATH-500 / LiveCodeBench are the long tail).

## 7. Data and storage

- **Responses with thinking:** sampling T 0.6 / top-p 0.95 / top-k 20 / min-p 0, seed 0 per request, 32K cap, context
  40,960. Order: (1) eval sets (NEWMIX val/test 600 + 600, OOD v4 1,010), (2) the 102K train prompts of n0001 (the
  same prompts as the short model, so short versus long is a paired comparison), (3) the rest of the 1.2M in the
  background, only if a data-scaling run is decided. Release `t0001-*` in trajectories-v2, with provenance as usual.
- **Hidden states:** a raw 6-layer bf16 store costs 49 KB per token, so at 5,081 tokens per answer (pilot mean) a 102K store
  would take ≈ 27 TB, more than the 24 TB free on /workspace, which is shared with the full-data run. Instead, the drafter context is
  stored **after its fixed projection**: `hidden_norm(fc(aux))`, 4,096 bf16 = 8 KB per token (`fc` is not adapted,
  `core.py:418`). The supervision layer 36 adds 8 KB per token, and the target's logits are recomputed from it, so the
  store costs ≈ 16 KB per token (3× smaller). This needs one check: training on projected states must be bit-identical
  to training on raw states on 32 rows, the same kind of check as online ≡ offline.
  **102K thinking store ≈ 0.55B tokens × 16 KB ≈ 8.8 TB** (24K subset ≈ 2.1 TB). Eval sets are stored raw:
  ≈ 2,210 rows × 5K tokens × 49 KB ≈ 0.55 TB, so the old eval code also runs on them.
- **Training on a store vs online:** a store lets the eight GPUs train in parallel from one copy (as AMB_RANK did). The
  online path (extractor + trainer, `amb_full`) needs one extractor GPU per trainer.

## 8. GPU orchestration (8 × H100 80 GB, this box)

Hours are counted from the user's go. Times not marked as measured are estimates, and are re-estimated after each
smoke.

| Phase | Hours | GPUs | Work | Exit gate |
|---|---|---|---|---|
| A0 eval responses | 0 – 0.5 | 0–7 | thinking answers for NEWMIX val + test (1,200) and OOD v4 (1,010), 32K cap | rows, cap/loop rates per subset |
| A1 train responses | 0.5 – 9.5 | 1–7 | thinking answers for the 107,100 n0001 prompts (same prompts as the short model) | release `t0001-102k` + provenance |
| B0 drift check | 0.5 – 4 | 0 | lift the 8K limits; τ(t) logging; raw eval store for test (600 rows); curves for base, static-short, AMB-short P=0 | **GO only if base τ(t) falls with t** (teacher-forced); else rethink the metric before spending GPU days |
| C code (CPU + GPU 0) | 4 – 10 | 0 | P-refresh eval (stale/recompute KV), cut-point sampler, projected-state store + bit-identity check, teacher-forced TTS (S = 1 round and 256 tokens, r16, q/o + MLP), unit tests | regression green; projected ≡ raw on 32 rows |
| D store fill | 10 – 16 | 0–7 | projected store for 102K (≈ 8.8 TB) + raw eval stores; extraction is prefill only and the limit is likely BeeGFS writes | online ≡ offline on 32 rows; disk ≥ 10 TB free after |
| E smokes | 16 – 17 | 0–2 | 60 updates each; measured s/update decides the epochs | s/update, memory |
| F training | 17 – ≈ 40 | 0, 1, (2) | G0 **AMB-long** r64 cut-point, 17,000 updates (102K × 3 / 18; est. 16–27 h at 1.5–2.5× short's 2.2 s/update); G1 **static-long** r64; G2 AMB-long q/o-only only if stale ≠ recompute | W&B, HF private, GENDIAG |
| F′ short-row evals | 17 – 24 | 3–7 | short row × P ∈ {0, 256, 512, 1024, 2048}, stale + recompute; static-short; base; **TTS** baselines (S = 1 round ≈ 14 GPU-h, S = 256 ≈ 0.5 GPU-h) | first half of the matrix |
| F″ backfill | 24 – … | 3–7 when free | rest of the 1.2M thinking responses (≈ 6B tokens ≈ 7 days on 4 GPUs; 3.9 days on all 8 once training ends) | only if the user decides on a data-scaling run |
| G long-row evals + report | ≈ 40 – 46 | 0–7 | long row × P, AMB-long + TTS, reading controls per window, paired CIs, matrix, report + page | `reporting/dflash/LONGHORIZON.md` |

**Matrix filled ≈ 2 days after the go; the whole 1.2M with thinking is ≈ +4 days of all 8 GPUs.** The other box can
take it after the full-data AMB run ends (ETA ≈ 2026-12-05).

Design choices:

- **Generation goes first and is order-sensitive.** The eval sets come first (30 min), so B0 can test the premise
  (does τ fall with position?) while the train set generates. If B0 fails, at most 9 GPU-hours of generation have been
  spent, and the data is still useful.
- **102K, not 1.2M, for the matrix.** It uses the same prompts as the short model, so short versus long is paired. It
  fits on disk as a projected store, and it is 8 h instead of 4 days. A 1.2M thinking run is a later data-scaling
  question; on short data, 24K → 102K moved test τ by +0.088 for AMB and +0.036 for static (AMB.md), so scaling still pays,
and long data should repeat that step (24K vs 102K thinking) before going to 1.2M.
- **One store, many consumers.** As in AMB_RANK, all GPUs read one store (8 lanes peaked at ≈ 950 GiB host anon; the
  long-row RAM cache is set to 80 GiB per lane).
- **The long row is one generator trained across all P**, so the 4 columns cost 1 training, not 4.

## 9. Later, not in this plan's runs

- Live check in vLLM (DFlash serving export is not implemented, `serving/bundle.py`): live AL on 64 AIME/LCB prompts
  for base vs AMB-long P=512, against the paper's DFlash numbers (Qwen3-8B LCB 2.9 → 4.5 with TTS).
- Adaptive refresh (refresh when rolling acceptance drops by δ) and accept-history conditioning
  (`future_chunked_lora_refresh.md`).
- Rank sweep for the long generator (AMB_RANK: quality is flat beyond r256–r512).

## 10. Risks

- **Base drift might not reproduce under teacher forcing.** Teacher forcing removes the compounding of the drafter's
  own errors, but DFlash also conditions on target states, so position effects should still show. Check this first, in
  phase B0.
- **A redundant condition.** If the state at c carries little beyond what the drafter already attends to, refreshing
  adds nothing (GENDIAG: ≈ 1 % of the per-row gradient is row-specific at 4K). The reading controls per window measure
  this: own window vs another row's window at the same position.
- **Disk:** the store must fit beside the full-data run; projected states (§7) keep it within budget.
- **Host RAM:** 8 parallel trainers peaked at ≈ 950 GiB of host anon memory in AMB_RANK (store RAM cache 120 GiB
  each). Long rows need smaller caches.
