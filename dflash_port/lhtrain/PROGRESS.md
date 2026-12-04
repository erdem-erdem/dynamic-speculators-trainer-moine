# LHTRAIN progress

## 2026-12-04
- Storage estimate for a store of the 100K thinking data, and an inventory of all existing stores:
  [`../STORAGE.md`](../STORAGE.md). A raw store would be 38.5 TB (24 TB free); a projected one 12.8 TB.
- Checked in code: one vLLM extractor can serve several trainers. Request files are `{request id}.safetensors` and
  each trainer deletes only its own. Online files are per request and never shared; only a disk store shares files.
- Decisions D1–D9 (PLAN §1): online shared vLLM for training, small eval store, 5 arms, 1 epoch, window-mean
  condition; the 24K comparison against the existing arms.
