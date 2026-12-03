# LONGHORIZON roadmap v2 (2026-12-03)

> Replaces the order of `PLAN.md` §8. Inputs: the user's notes of 2026-12-03 (window conditioning q + dec, prompt
> discriminability / no down-projection, an embedding model instead of the encoder; Nemotron first). Method framing
> and TTS-as-bar: `reporting/dflash/experiment_suggestions/longhorizon_method_ideation_2026-12-02.md`.
> [m] = measured, with source.
>
> **Current focus (2026-12-03, user): WINPROBE**, atomic checks of what windows of thinking answers hold, in target
> states, UltraBERT-150M/380M, a TopK SAE and (bonus) an MLP up-projection: `dflash_port/winprobe/` (PLAN, TODO,
> PROGRESS); report `reporting/dflash/WINPROBE.md`. The phases below wait.
>
> **Full list of open design questions and shared requirements (2026-12-03):** [DESIGN_SPACE.md](DESIGN_SPACE.md).
> **Thinking-mode training data (THINKDATA, 2026-12-03):** release `t0001-nemotron-100k`, 100K train + 600 val + 600 test + OOD v4. Working record: [`../thinkdata/`](../thinkdata/PLAN.md), report `reporting/dflash/THINKDATA.md`.
> Ideas beyond the user's are parked in `reporting/dflash/FUTURE_DIRECTIONS.md` §4.

## Where we start

- [m] Base drafter drift on NEWMIX thinking eval answers: τ 5.00 → 2.84 from 2–3K to 15–16K, on the same 116 rows,
  while the target's own confidence rises. (`drift_base/`, page.)
- [m] GENDIAG (4K–102K no-think): the generator's per-row variation is alive at every encoder stage, but it is
  category-structured (η² ≈ 0.7, ≈ 4 principal directions) and not useful. The reproducible row-specific gradient is
  ≈ 1 % of the gradient energy, so **the information was not lost in the encoder; there was little per-row need to
  begin with**. Tools to measure both sides already exist: the stage probe (`diagnostics.py`: spread, participation
  ratio, η² per stage) and the split-half gradient budget (`gendiag/direction.py`).
- [m] Nemotron thinking answers are long: median 4,850 tokens, code 11,528, math 11,180; 64 % of code and 75 % of math
  answers exceed 8K. NEWMIX: median 2,706.
- [m] **R0 done (2026-12-03), Nemotron drift:** 2,400 pilot answers, 1.17M blocks. Same 321 rows ≥ 16K: τ 4.12 (3–4K)
  → 2.47 (15–16K), target top-1 0.84 → 0.90. Slope from 2K on −0.180/1K [−0.191, −0.169], 93 % of 996 rows decline;
  math −0.24, stem −0.21, code −0.10. Stronger than NEWMIX (−0.139, 86 %). (`drift_nemotron/summary.json`, page.)
- [m] Nemotron pilot share of answers > 4K: math 98.5 %, code 83.5 %, stem 26.7 %, chat 6.3 % (all 54 %).

## Two quantities decide every conditioning question

For any condition (prompt summary, window `[-512:]`, `[-1024:]`, `[-2048:]`, raw states, an embedding model):

1. **Distinctness of the input:** do windows from different rows differ, *within a domain*?
   - **Metrics:** between-row / within-row variance ratio, η² of row id vs domain, participation ratio,
     nearest-neighbour self-retrieval (a window from one half of a trace finds the same trace's other window among
     100), cosine-similarity spread.
   - **Preprocessing:** whitened per layer, because raw Qwen3 states are dominated by a few massive-activation
     dimensions and would show fake similarity.
2. **Distinctness of the need:** do those rows want different adapters at that point of the trace?
   - **Metric:** the split-half gradient budget at the window, i.e. the gradient of the drafter loss w.r.t. the AMB
     core / ΔW on the next window, split into shared, between-domain, within-domain reproducible and noise energy.

**Alignment:** do similar inputs want similar adapters? That is the similarity structure of (1) against (2)
(RSA / CKA, and kNN: does the nearest window by features also have the nearest gradient).

A condition is worth training on only if (1) **and** (2) are clearly higher than the prompt-only baseline, and they
are aligned. (1) alone is not enough: GENDIAG had (1) and lacked (2).

## Phases

| # | What | GPUs / time | Output | Gate |
|---|---|---|---|---|
| **R0** | **Nemotron drift:** base drafter τ(t) on the 2,400 Nemotron thinking pilot answers; same harness and views as the NEWMIX drift (fixed rows, per category, target confidence) | 8 GPUs, minutes | page section "Does the base drafter drift? (Nemotron)" | the nature of the drift on Nemotron: onset, slope, per category |
| **R1** | **Nemotron long-trace data:** select prompts, generate with thinking (T 0.6 / top-p 0.95 / top-k 20, 32K cap), **keep answers > 4K tokens** (user). Plus a Nemotron long eval set (held-out prompts, same rule) | 8 GPUs, ≈ 6–7 h per 24K kept rows | release `t0001-nemotron-long` + eval split | rows, kept rate per category |
| **R2** | **Idea 1, measured:** window distinctness (1) and need (2) on 100 rows per domain. Windows `[-512:]`, `[-1024:]`, `[-2048:]` ending at several points of the reasoning (not only at the very end, which is the answer after `</think>`), against the prompt summary; per layer, per pooling (mean, last token, attention-free max) | 1–2 GPUs, ≈ 1 day incl. code | distinctness / need / alignment tables per window and domain | which window lengths and positions carry distinct, needed, aligned information |
| **R3** | **Idea 1, tested on existing systems:** (a) zero-shot: today's AMB r64 and big generator r64 conditioned on the window summary at c (refresh every P) instead of the prompt, τ(t) on long eval traces; (b) retrain the same architectures with prompt + window conditioning (cut-point objective) on R1 data | (a) hours; (b) 1 GPU per arm, ≈ 1 day | τ(t), area under gain, reading controls per window (own window vs another row's at the same position) | does window conditioning beat prompt-only on long traces, and is the per-window part used |
| **R4** | **Idea 2, isolated:** first the cheap check, distinctness at each encoder stage (summary 20,480 → encoder 512 → condition 32 → z) on R2's windows; then one ablation run per variant, everything else equal to the best R3 arm: condition 32 (today) / 256 / no down-projection (raw states into the trunk) / up-projection | probe hours; 1 GPU per arm | stage-wise distinctness; τ(t) per variant | only if the probe shows the bottleneck *loses* distinctness that R2 found useful |
| **R5** | **Bonus, an embedding model instead of the encoder:** same (1) / (2) / alignment probe with frozen features from a text embedding model on the window text; train an arm only if its alignment beats the target states | probe ≈ 0.5 day | probe table | see the note on embedders below |
| **R6** | then the earlier steps: TTS teacher-forced test curve (the bar), short-generator curves, the {short, long} × P matrix with the winning conditioning | | matrix + TTS row | beat TTS's area at 8K / 16K / 32K |

R0 → R1 → R2 runs as a chain. R3a can start as soon as R1's eval set exists. R4 and R5 probes reuse R2's code and data.

## Notes on the three ideas

- **Idea 1 (q + dec, trailing windows).** This is the right precondition check, and long traces are where it can
  differ from GENDIAG. The trace develops its own content, so the windows may carry what the prompt did not. Two
  cautions: slice windows inside the reasoning at the refresh points, not only `[-k:]` of the full answer (the end is
  the final answer, a different phase); and check the need (2), not only the input (1).
- **Idea 2 (no down-projection / up-projection).** It cannot add information, only capacity and a different
  optimisation. GENDIAG found the variation alive after the bottleneck, so the bottleneck was not the limit at 4K. It
  may matter for windows, which carry more detail than a prompt summary. The stage probe tells us before we spend a
  training run. Risk: more capacity on a weak signal means memorisation (GENDIAG 4K).
- **Bonus (embedding model).** It is a cheap probe and worth running. Expectation: it encodes topic and semantics,
  which is what routing already captures. The target's states are richer for this task, because they literally
  determine the target's next tokens, and they are free at serving. An embedder adds a second model, a tokenizer
  mismatch, a 512-token limit per pass, and latency at every refresh. A middle option to test alongside: frozen
  target states with no learned encoder (fixed pooling + a linear head). That shows whether *learning* the encoder
  matters at all.
