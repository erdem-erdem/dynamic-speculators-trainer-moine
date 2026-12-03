# THINKDATA — thinking-mode data for the long-horizon generator (t0001-nemotron-100k)

Request (user, 2026-12-03): build data with Qwen3-8B **thinking** answers. Use Nemotron prompts and sampled decoding
with a 32K cap: 100K train rows, plus validation and test sets of 600 rows each (equal across Nemotron domains). OOD v4
is generated with the same settings. Prepare everything end to end for training and report how many tokens come from
the prompt, the thinking and the final answer. Training choices come later. The scenario/shared design list is in
[`../longhorizon/DESIGN_SPACE.md`](../longhorizon/DESIGN_SPACE.md).

Code: `scripts/dflash_port/thinkdata/build_think_release.py` (select / generate / package / stats),
launcher `scripts/dflash_port/thinkdata/generate.sh`, tests `tests/unit/scripts/test_think_release.py`.
Work dir: `output/dflash-lora/thinkdata/t0001-nemotron-100k/`. Release:
`datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k/`.

## Decisions (taken without asking, as instructed)

| # | Decision | Why |
|---|---|---|
| D1 | Prompt source: r0002-100k (Nemotron-Post-Training-Dataset-v2-decontaminated @ 789a044d), math/code/stem/chat | Same source as all earlier releases. Its prompts are already in Qwen3 chat-template token form. |
| D2 | Thinking prompt = the r0002 prompt with the trailing empty think block `<think>\n\n</think>\n\n` removed | This gives exactly the template with thinking on. A row without the block raises an error. |
| D3 | Sampling T 0.6, top-p 0.95, top-k 20, min-p 0, seed 0 per request | Qwen3's recommended thinking settings (generation_config.json). Same as the pilot. |
| D4 | max_tokens = min(32,768, 40,960 − prompt), vLLM max-model-len 40,960 | "32K cap". The longest prompt is 4,092 tokens, so every row gets the full 32,768. |
| D5 | Dedupe on exact prompt tokens across all splits and OOD v4 | r0002 repeats prompts (code: 6,448 duplicates). No prompt appears twice anywhere. |
| D6 | **Train is not equal per domain:** code 20,752, math 25,288, stem 26,980, chat 26,980 = 100,000 | Code has only 21,052 unique prompts (300 go to val/test). The s0002 catalog has the same 21,052, and r0001 adds none. Equal train would cap the total at 83K. The user asked for "equal" only for val/test, and for 100K. Train takes every code prompt and spreads the rest evenly (water-filling). A code top-up from the raw HF source was rejected: it would need new formatting and selection code, which is a reproducibility risk for ~4K rows. |
| D7 | Val 150 + test 150 per domain, from r0002's **validation** split, seeded shuffle (seed 20261203) | Equal per domain, as asked. Train uses r0002's train split first, then the unused validation-split rows. |
| D8 | Release layout = n0002-full convention (`local_campaign.read_trajectories`); held-out rows in subsets 0–5 (val {0,2,4}, test {1,3,5}); eval_splits.json in NEWMIX format | The existing loader and eval code read it unchanged. |
| D9 | The bank config field `hidden_states.sequence_length` stays 8192 | Loader-compatibility field only (no hidden states are stored). **The training code's 8K length limits must be lifted before training on this data** (answers reach 32K). |
| D10 | Generation order: validation → test → OOD v4 → train, sharded row % 8 over 8 GPUs | The evaluation sets finish within the first hour. Train fills the rest. |

## Steps
1. select → `selection.parquet` (102,210 rows) ✓
2. generate on 8 × H100, resumable (one JSONL line per finished row), ~11–16 h estimated from the pilot
3. stats → `stats.json`, `stats_table.md`, `lengths.parquet` (prompt / thinking / answer tokens, caps, loops)
4. package → release + `eval_splits.json` + `ood-v4/`; check with the loader
5. report → `reporting/dflash/THINKDATA.md`

## 8K touchpoints in the generator training code (to review before training on 32K answers; not changed here)
| Where | What |
|---|---|
| bank config `hidden_states.sequence_length` (8192) | Used as the context bound in `study_replay.py` (replay stops at it) and `online_feedback.py` (rollout limit). The release keeps 8192 so the loader's equality check passes; raising it means a new bank config **and** release field together. |
| `config.py` `token_budget = 8192` | Per-update token budget. |
| `ood_set.py` `CONTEXT_LENGTH = 8192` | OOD v4 prompt/answer context of the non-thinking set. |
| `study_inputs.py` `8192 - len(tokens)` | max_output_tokens bound for study inputs. |
