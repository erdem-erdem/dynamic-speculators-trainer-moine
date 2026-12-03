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
