# LONGHORIZON progress

## 2026-12-02
- `.venv-vllm/bin/python` pointed to `/usr/bin/python`, which no longer exists (container reset) → repointed to
  `/usr/bin/python3.12` (vLLM 0.31.0 imports).
- No-think lengths (n0002-full, 1,200,192 rows): `output/dflash-lora/longhorizon/lengths/n0002_full_lengths.parquet`.
- Thinking pilot (`scripts/dflash_port/longhorizon/think_pilot.{py,sh}`): 2,400 prompts, 8 GPUs, 09:50–10:06 UTC,
  12.19M generated tokens, 0 failures. Results in PLAN §3. Histograms: `scripts/dflash_port/longhorizon/length_hist.py`.
- Plan: `PLAN.md`. Page: https://claude.ai/artifact/N4C4f1pRH7sj56JaNfpw4e (source `reporting/dflash/pages/longhorizon/`).
- The full-data AMB run (`amb_full`) runs on another box that shares /workspace (update ≈ 99K / 199K at 09:37).
- Waiting for the user's go; nothing else is running on this box.

## 2026-12-02 (afternoon): Nemotron pilot, thinking eval answers, drift check (user)
- **Generation** (`think_gen.{py,sh}`, one server per GPU, 11:17 → 12:07): eval sets first, then Nemotron.
  - NEWMIX validation 600 + test 600 + OOD v4 1,010 with thinking (`evals_think/`): 10–16 min per GPU.
    Medians: test 2,700, validation 2,704, OOD 1,863 (AIME25 16,295, LiveCodeBench 13,275).
  - Nemotron pilot (`pilot_nemotron/`): 2,400 r0002-100k train prompts, 600 per category; prompts = stored no-think
    prompts minus the empty think block. 19–27 min per GPU, ≈ 1,900 tok/s saturated (NEWMIX ≈ 2,500).
    Median 4,850 (code 11,528, math 11,180, stem 2,504, chat 1,472); no-think r0002 median 836.
- **Histograms** (`length_hist.py`): both datasets, log2 and linear bins; PNGs + `hist.json` in `lengths/`.
- **Extraction check** (`drift.py check --n 40`): HF transformers states vs the vLLM store on 40 rows: cos ≥ 0.9997,
  τ diff −0.014 ± 0.019 (`drift_base/check.txt`).
- **Drift check** (`drift.{py,sh}`, base z-lab drafter, 2,210 rows, 654,988 blocks, ≈ 2 min on 8 GPUs):
  - Rows whose reasoning reaches 16K (116): τ 5.00 at 2–3K → 2.84 at 15–16K. The target's top-1 confidence
    rises over the same span (0.857 → 0.910): the drift is in the drafter, not in content difficulty.
  - Within rows, after the 2K warm-up: −0.139 τ per 1K [−0.159, −0.118], 86 % of 438 rows decline.
  - Warm-up: τ lowest in the first 1K tokens of reasoning (3.4–3.7). Answer phase after `</think>`: τ 4.93 vs
    reasoning 3.85.
  - Open: is this a position effect (drafter trained on shorter contexts) or attention dilution over a long
    context? Truncating the drafter's context would separate the two.
- Page v2: same URL. Nothing running.
