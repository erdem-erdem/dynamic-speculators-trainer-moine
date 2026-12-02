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
