# LHTRAIN progress

## 2026-12-04
- Storage estimate for a store of the 100K thinking data, and an inventory of all existing stores:
  [`../STORAGE.md`](../STORAGE.md). A raw store would be 38.5 TB (24 TB free); a projected one 12.8 TB.
- Checked in code: one vLLM extractor can serve several trainers. Request files are `{request id}.safetensors` and
  each trainer deletes only its own. Online files are per request and never shared; only a disk store shares files.
- Decisions D1–D9 (PLAN §1): online shared vLLM for training, small eval store, 5 arms, 1 epoch, window-mean
  condition; the 24K comparison against the existing arms.
- **GPU partition (user):** 1 GPU vLLM shared by the 5 long-horizon trainers, 5 GPUs for those trainers, 2 GPUs for the
  24K comparison (GPUs 0, 1). The 24K arms are tested under exactly their training conditions.
- **Track B code:** `online.summary_features` (new, default None = unchanged behaviour). A features file
  (`generator/summary_features.py`, keyed by sha256 of the prompt token ids) replaces the last-token summary for
  every row: train, validation, test and OOD. Nothing falls back silently:
  - no summary extraction is queued;
  - `_accept` records no last-token vector;
  - the persistent and legacy summary caches are keyed by the features identity;
  - a missing prompt raises `KeyError`;
  - the generator input width comes from the file;
  - training writes `summary_features.json` next to `checkpoint.pt`, and `offline_eval._load_trained` refuses to
    evaluate a run with different features, or with features it was not trained with.
  - Tests: `tests/unit/generator/test_summary_features.py` (4 pass, including a full tiny campaign on features with no
    prompt requests).
- Features (`scripts/dflash_port/feat24k/build_features.py`) over 51,410 distinct prompts (subsets 0–7 of n0001-102k
  + OOD v4):
  - `tmean`: fp32 mean of the stored bf16 states over all prompt tokens, layers 2–34, 20,480 dims. Rows not in the
    24K store are skipped.
  - `ultrabert150m`: decoded prompt text, mean over non-special tokens, layers 12/18/24, 2,304 dims.
  - No normalisation, as for B0's raw states.
- Recipes `examples/dflash-lora/feat24k/generator_r64_24k_{tmean,ub150}.yaml`: B0's recipe plus `summary_features`
  only. Matrices `matrices/feat24k_{tmean,ub150}.yaml`. Launcher `scripts/dflash_port/feat24k/run.sh` (lanes on GPUs
  0 / 1 start when their features file exists; HF private).
- Features built: `tmean` 27,410 prompts (24,000 of the 51,410 not in the 24K store; 308 s), `ultrabert150m` 51,410
  prompts (810 s). Generator regression with the change: 580 passed, 10 skipped (`logs/regression_featB.log`).
- 12:02 / 12:13 UTC: both lanes failed at W&B init (no API key on this box; logs kept as `*_nowandb_fail.log`).
  12:19 UTC: relaunched with the user's key passed through the environment only (not written to disk).

### 2026-12-04: Track A decisions (user)

- P ∈ {256, 512, 1024, 2048}, equal rows per P; P = 0 is evaluated with the c = 0 adapter kept (PLAN D10).
- Refresh eval: recompute first, stale K/V second (D11). Implementation by virtual rows (D12).
