# THINKDATA progress

## 2026-12-03
- Selection done (`selection_report.json`). Duplicates removed: math 1,912, code 6,448, stem 0, chat 93. There is no
  overlap between categories or with OOD v4. Rows: train 100,000 (code 20,752 / math 25,288 / stem 26,980 /
  chat 26,980), validation 600, test 600 (150 per domain each), OOD v4 1,010. Selection takes 31 s.
- Unit tests: 9 pass (`tests/unit/scripts/test_think_release.py`).
- Generation started: `generate.sh`, 8 GPUs (servers on ports 8100–8107), provenance in `<work>/provenance/gpu*/vllm`,
  logs in `<work>/logs/gen_*`.
