# THINKDATA — thinking-mode training data for the long-horizon generator (t0001-nemotron-100k)

**Status (2026-12-04):** data ready. Generation, packaging, a check with the existing training loader, and the HF upload
are done. Training choices and settings are not part of this work (user: "will come later").
Working record: [`dflash_port/thinkdata/`](../../dflash_port/thinkdata/PLAN.md). Code: `scripts/dflash_port/thinkdata/`.

## What was built

Qwen3-8B answers with **thinking on** for Nemotron prompts and the OOD v4 prompts, all generated with the same
sampling settings:

| Split | Rows | Per domain |
|---|---:|---|
| train | 100,000 | code 20,752 · math 25,288 · stem 26,980 · chat 26,980 |
| validation | 600 | 150 each |
| test | 600 | 150 each |
| OOD v4 | 1,010 | 11 benchmark subsets (same prompts as the non-thinking OOD v4) |

- **Sampling:** T 0.6, top-p 0.95, top-k 20, min-p 0, seed 0, max_tokens 32,768, context 40,960 (Qwen3's
  thinking-mode recommendation). Prompt = the r0002 prompt with the empty `<think>\n\n</think>\n\n` removed, i.e. the
  chat template with thinking on.
- **Prompts:** r0002-100k (Nemotron-Post-Training-Dataset-v2-decontaminated @ 789a044d). Duplicates removed on exact
  prompt tokens (math 1,912, code 6,448, chat 93). No prompt appears in more than one split or in OOD v4.
- **Train is not equal per domain.** Code has only 21,052 distinct prompts (r0001 and the s0002 catalog add none). Equal
  train would cap the total at ~83K. Train therefore takes every code prompt and spreads the remainder evenly. The user
  asked for "equal" on validation/test only; those are exactly 150 per domain.
- **Generation:** 8 × H100, one vLLM server per GPU, rows ordered validation → test → OOD v4 → train. All 102,210 rows
  have answers and no row failed. Wall time 15:11 UTC 2026-12-03 → 06:48 UTC 2026-12-04 (~15.5 h, including a
  restart at 16:10; see Engineering notes).

## Token statistics (measured)

**Train, 100,000 rows: 782.9M tokens.**

| | Prompt | Thinking | Final answer | Total |
|---|---:|---:|---:|---:|
| Tokens | 29.3M | 672.2M | 81.4M | 782.9M |
| Share of all tokens | 3.7 % | 85.9 % | 10.4 % | 100 % |
| Mean per row | 293 | 6,722 | 814 | 7,829 |

Thinking is 89.2 % of the generated tokens. Generated length: p50 4,375, p90 19,222, p99 32,768 (cap).

By domain (train):

| Domain | Rows | Prompt mean | Thinking mean | Answer mean | Thinking share of generated | Tokens (M): prompt / thinking / answer | > 8K | > 16K | 32K cap |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| math | 25,288 | 96 | 11,852 | 950 | 92.6 % | 2.4 / 299.7 / 24.0 | 72.8 % | 23.4 % | 2.4 % |
| code | 20,752 | 494 | 12,747 | 771 | 94.3 % | 10.2 / 264.5 / 16.0 | 66.6 % | 36.5 % | 2.7 % |
| stem | 26,980 | 199 | 2,761 | 704 | 79.7 % | 5.4 / 74.5 / 19.0 | 6.2 % | 0.7 % | 0.0 % |
| chat | 26,980 | 418 | 1,240 | 828 | 59.9 % | 11.3 / 33.5 / 22.4 | 2.0 % | 0.9 % | 0.8 % |

- math + code are 46 % of the rows but 79 % of all tokens (617M of 783M).
- Validation and test match train closely: thinking means 7,458 and 7,553, answer means 808 and 982, and 1.3 % / 2.3 %
  of rows hit the cap.
- **OOD v4** (1,010 rows, 4.6M tokens) is shorter overall: mean thinking 3,850, answer 430. aime25 is the long
  tail: 23 % of its rows hit the cap and 17 % never close `</think>`. livecodebench has p50 11,600 and 42 % of rows
  over 16K. rag, summarization and translation are short (< 1.3K at p90).
- **Caps and loops:** 1,421 rows (1.4 %) hit the 32K cap. 0.8 % of train rows are capped **and** end in a repeating
  loop (detected on the last 512 tokens). 1.1 % never close the think block. These rows are kept and flagged in
  `metadata` / `lengths.parquet`; whether to drop or truncate them is a training choice.

Full tables: [`dflash_port/thinkdata/stats_table_final.md`](../../dflash_port/thinkdata/stats_table_final.md). Per-row
numbers: `generation/lengths.parquet` (on HF) and `stats.json` (percentiles per split × domain).

## Where it is

- **Local:** `datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k/`, 1.1 GB.
- **HF (private):** `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1` @ b927a3dd. 262 files: the release, eval_splits.json,
  ood-v4/, and generation/ (selection, stats, lengths, vLLM provenance per GPU, build scripts). All 222 local files
  were checked present with equal sizes. The token was used through the environment only and is not stored anywhere.
- **Loader check:** `local_campaign.read_trajectories` reads the release: 101 subsets, 100,000 train + 1,200 held-out
  rows, ids and order match the manifests. Validation vs test held-out subsets come from `eval_splits.json`
  ({0,2,4} vs {1,3,5}).

## Before training on it (open)

- The generator training code has 8K bounds: the bank's `hidden_states.sequence_length` (8192; replay and online
  rollout stop there), `token_budget` 8192, and `ood_set.CONTEXT_LENGTH` / `study_inputs` 8192. Sequences here reach
  36,860 tokens. The list is in [`PLAN.md`](../../dflash_port/thinkdata/PLAN.md#8k-touchpoints-in-the-generator-training-code-to-review-before-training-on-32k-answers-not-changed-here).
  The release keeps `sequence_length` 8192 only so the loader's equality check passes.
- No hidden states are stored. Any scenario that needs target states (window features, refresh) must extract them,
  and for 783M tokens that is a large job.
- Windowing, refresh schedule, generator inputs and the other scenario choices: [`DESIGN_SPACE.md`](../../dflash_port/longhorizon/DESIGN_SPACE.md).

## Engineering notes

- **Throughput:** ~3.5K generated tok/s/GPU at the start, falling to ~1.5–2.0K once answers grew. Decode was bound by
  KV-cache memory reads on 5–15K-token contexts. With `--max-num-seqs 512` the KV cache (~375K tokens/GPU) also
  overflowed (~70 preemptions/min/GPU). A restart with 56 cut preemptions to ~30/min but did not change throughput.
  The 4,399 rows finished before the restart were kept (resumable writer). FP8 KV would roughly double throughput but
  changes the target's numerics, so it was not used. Late in the run (short stem/chat rows) throughput was ~17K tok/s
  in total.
- vLLM provenance: `generation/provenance/gpu*/vllm/` is the second (final) launch. The first launch differed only in
  `--max-num-seqs 512`.

## Limits

- One sample per prompt (seed 0). No correctness filtering. The answers are the target's own distribution, not checked
  for correctness.
- Code train has 23 % fewer rows than stem or chat (18 % fewer than math) (see above).
- OOD v4 prompts are shared with the non-thinking OOD v4 set; the contamination notes of that set apply.
