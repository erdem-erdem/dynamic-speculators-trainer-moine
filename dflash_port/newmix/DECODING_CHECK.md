# NEWMIX decoding check: greedy vs sampling (2026-11-20)

**Question (user):** fill the activation stores with greedy responses, unless Qwen3-8B loops under greedy; then use
temperature sampling.

**Decision: temperature sampling (the r0001 settings: T 0.7, top-p 0.8, top-k 20, seed 0).** Greedy loops on 2.2 % of
prompts (math 6.6 %, formal 4.2 %), 3× the sampling rate, and fails the rule fixed before the run (≤ 1 % overall and
≤ 3 % in every category).

## Setup

- **Prompts:** 1,000 drawn (seed 20261120) from the store candidate pool, i.e. per domain the first 17,000 train rows
  by `sample_order`, with formal in equal thirds of SQL / Lean / TikZ. Counts: chat, code, formal and math 167 each;
  roleplay and science 166 each. Every sub-domain is present.
- **Model:** Qwen3-8B (`models/qwen3-8b`, rev b968826d) served by vLLM via `launch_vllm.py responses
  --strict-provenance`. Chat template with thinking off. Cap min(4,096, 8,192 − prompt tokens), the same as the stores.
- **Arms:** both answer the same prompts.
  - Greedy (temperature 0).
  - Sampling (T 0.7, top-p 0.8, top-k 20, seed 0; the settings of the Nemotron r0001 / r0002 releases).
- **Loop metric:** `loop` = the response hits the token cap **and** its last 512 tokens are a verbatim cycle: for some
  period p ≤ 256, ≥ 95 % of those tokens equal the token p positions earlier. Also reported:
  - cap rate;
  - distinct-4-gram ratio (low = repetitive, < 0.5).
- **Files:**
  - Scripts: `scripts/dflash_port/newmix/decoding_check.{py,sh}`.
  - Data: `output/dflash-lora/newmix/decoding-check/` (prompts, responses, per-row metrics, `summary.json`,
    `greedy_loop_examples.md`, vLLM provenance per arm).
- **Time:** about 2 minutes per arm on one H100.

## Results

| | Greedy | Sampling |
|---|---:|---:|
| Loop rate (cap inside a verbatim cycle) | **2.2 %** (22) | **0.7 %** (7) |
| Hit the token cap | 3.7 % | 2.0 % |
| Median / p90 response tokens | 722 / 1,720 | 723 / 1,646 |
| Mean distinct-4-gram ratio | 0.816 | 0.829 |
| Responses with distinct-4 < 0.5 | 6.1 % | 3.9 % |

Paired over the same prompts: 19 prompts loop only under greedy, 4 only under sampling, and 3 under both.

**Loop rate by category (greedy / sampling):**

| Category | Greedy | Sampling | Greedy cap rate |
|---|---:|---:|---:|
| chat | 0 % | 0 % | 0 % |
| code | 1.2 % | 0 % | 1.2 % |
| formal | **4.2 %** | 2.4 % | 7.2 % |
| math | **6.6 %** | 1.8 % | 11.4 % |
| roleplay | 0 % | 0 % | 0 % |
| science | 1.2 % | 0 % | 2.4 % |

**Where greedy loops (sub-domain, greedy loop rate):**

| Sub-domain | Greedy loop rate | Note |
|---|---:|---|
| Lean | 11.8 % | sampling 7.8 % |
| math geometry | 12.2 % | sampling 0 % |
| math number theory | 5.6 % | |
| math algebra | 3.9 % | sampling 0 % |
| math combinatorics | 4.3 % | |
| math logic puzzles | 1 of 2 | sampling: both loop |

Code, TikZ, biology and chemistry each have 1 or 2 greedy loops.

**What the loops look like** (`greedy_loop_examples.md`): verbatim cycles in the reasoning, repeated until the cap. A
logic puzzle repeats "Still invalid. Try: In long jump: Adorf = 8 …" with a period of 142 tokens. A geometry solution
re-derives "h = R√2 … So again, this gives us the same relationship." with a period of 185. An inclusion-exclusion
answer repeats "120 − 135 = −15 … This is not possible". These are the classic greedy failures on hard math and
proofs, not artefacts of the metric.

## Consequences

- The stores use the r0001 sampling settings, so the new data is generated exactly like the Nemotron releases.
- Sampling still loops on 0.7 % of prompts (mostly Lean). As in the Nemotron releases, these rows are **kept**, since
  they are what the target produces. The release records `finish_reason` per row and the count of capped rows.
- The greedy result also matters for serving evaluation: if evaluation decodes greedily, math and Lean prompts can run
  into cycles. This is not part of this task.
