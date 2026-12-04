# THINKDATA progress

## 2026-12-03
- Selection done (`selection_report.json`). Duplicates removed: math 1,912, code 6,448, stem 0, chat 93. There is no
  overlap between categories or with OOD v4. Rows: train 100,000 (code 20,752 / math 25,288 / stem 26,980 /
  chat 26,980), validation 600, test 600 (150 per domain each), OOD v4 1,010. Selection takes 31 s.
- Unit tests: 9 pass (`tests/unit/scripts/test_think_release.py`).
- Generation started: `generate.sh`, 8 GPUs (servers on ports 8100–8107), provenance in `<work>/provenance/gpu*/vllm`,
  logs in `<work>/logs/gen_*`.
- Dry run of `package` + `stats` + `local_campaign.read_trajectories` on placeholder answers (scratch copy, deleted
  afterwards): the loader accepts all 101 subsets (100,000 train + 1,200 held-out, the last subset per category is
  partial with expected_counts, e.g. code-00020 has 752 train rows). eval_splits.json has 600 validation + 600 test,
  and 12 OOD v4 files are written. The pipeline is ready for the real answers.
- Generation running since 15:19 UTC: all 8 servers came up on the first attempt. Early throughput is ~3.5K generated
  tok/s per GPU (~28K tok/s in total). KV cache is ~98 % full, with ~38 requests running per GPU and the rest waiting.
  Some preemptions occur (recompute; harmless for sampling correctness). Expected total ~0.8B generated tokens,
  so roughly 8–12 h.
- 15:48 UTC: **validation 600, test 600 and OOD v4 1,010 all have answers** (29 min after start). Interim table:
  [`interim_stats_eval_2026-12-03.md`](interim_stats_eval_2026-12-03.md). Held-out Nemotron: thinking is ~89 % of
  generated tokens, the mean answer is ~8.5K tokens (code ~14.8K, math ~12.9K, stem ~3.4K, chat ~2.3K), and 2.3 % / 1.3 %
  hit the 32K cap (test / validation). OOD v4: mean ~4.3K. aime25 hits the cap on 23 % of rows; livecodebench is long (p50 11.6K).
- 16:10 UTC: throughput had fallen to ~1.7K tok/s/GPU, with ~70 preemptions/min/GPU (KV cache full as answers grow).
  Stopped my launcher (4,399 rows done; resumable) and relaunched at 16:20 with `--max-num-seqs 56`, client workers 96.
  After 25 min: still ~1.45–2.0K tok/s/GPU (~14K tok/s in total). Preemptions fell to ~30/min/GPU, but throughput
  did not change. **Reading:** decode is bound by KV-cache memory reads on 5–15K-token contexts (~40 sequences ×
  ~8K context × 144 KB/token ≈ 47 GB read per step), not by preemption. FP8 KV would roughly double it but changes the
  numerics of the target answers, so it was not used. Projection for the train rows: ~0.75B tokens at ~14K tok/s
  ≈ 15 h, so the run ends around 07:00 UTC on 2026-12-04.

## 2026-12-04
- 05:00 UTC: 53,472 / 102,210 rows done (0.64B generated tokens). Math is complete, code has 43 rows in flight, and
  stem (21.5K) and chat (27K) remain. ~17K tok/s in total; ~2 h left.
- User asked to push the data to HF (token passed via env only; the stored `~/.cache/huggingface/token` is untouched).
  Target: **private** dataset repo `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1` (the name the release already
  carries). Script `scripts/dflash_port/thinkdata/upload_hf.py`.
- 06:48 UTC: **generation done.** 102,210 / 102,210 rows answered, 0 failures, 0 server restarts after the 16:20
  relaunch. stats run automatically.
- package (4 min) → `datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k` (1.1 GB). Loader check on the
  real release passes (101 subsets, 100,000 train + 1,200 held-out; max seq_len 36,860).
- Train tokens: 782.9M = prompt 29.3M (3.7 %) + thinking 672.2M (85.9 %) + answer 81.4M (10.4 %). Cap 1.4 %,
  loop 0.8 %, unclosed think 1.1 %. Final table [`stats_table_final.md`](stats_table_final.md).
- HF upload → private `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1` @ b927a3dd (262 files; all 222 local files present
  with equal sizes; no secrets in uploaded files). Card copy: [`HF_DATASET_CARD.md`](HF_DATASET_CARD.md).
- Report: `reporting/dflash/THINKDATA.md`.
