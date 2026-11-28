# AMB full-data online run — progress

Goal (user 2026-11-28): train the AMB core generator (r64) on the full ~1.2M-row 6-domain release with activations
extracted **online** by a running vLLM verifier (no activation store). First question from the user: *can we train
our generators online at all, and is it equivalent to the offline (store) path?* This file records that check.
The full PLAN / launcher work is not started (user: no long run now).

## 2026-11-28 — online ≡ offline check (short smokes)

What was never exercised before: every training so far used `online.activation_store.mode: read`, which never
contacts vLLM (`OnlineActivations.check_server` returns early). Store fills used the same `OnlineActivations` class
and the same extractor flags, so extraction itself was known; the training loop pulling from vLLM was not.

Setup (all evidence under `/workspace/yusuf/runs/amb_full/`):
- Extractor: GPU 1, `launch_vllm.py train models/qwen3-8b --target-layer-ids 2 10 18 26 34 --include-last-layer
  --hidden-states-backend file --hidden-states-path /tmp/speculators-dflash-online-amb-full --strict-provenance
  --provenance-dir /workspace/yusuf/runs/amb_full/smoke_online/provenance/vllm -- <same vLLM flags as the NEWMIX 24K
  store fill>` (verified identical to `activation-store-newmix24k/provenance/vllm/vllm_command.txt` apart from the
  relative model path). Log `smoke_online/extractor.log`. Ready ≈ 9 min after start (cold).
- Online smoke: `examples/dflash-lora/amb_full/smoke_online_amb_r64.yaml` = `newmix/smoke_amb_r64_24k.yaml` with
  `online.activation_store: null` (60 updates, validation 0/30/60 on the 600 NEWMIX validation rows, same seed and
  rows). `run_arm.py ... --tier amb-full-smoke --mode train --no-wandb --no-hub --output-root
  /workspace/yusuf/runs/amb_full`, GPU 0. Completed.
- Noise floor: `examples/dflash-lora/amb_full/smoke_offline_rerun_amb_r64.yaml` (byte copy of the offline smoke, new
  name), store read, GPU 0.
- Comparison: `scripts/dflash_port/amb_full/compare_smoke.py OFFLINE_DIR ONLINE_DIR` (validation per subset +
  every checkpoint tensor); `scripts/dflash_port/amb_full/compare_extraction.py 64 OUT` (read-only: 32 validation +
  32 train rows re-extracted through the running vLLM, compared with the 24K store).

Results:
| check | result |
|---|---|
| offline 11-21 vs offline rerun | **bit-identical**: 298/298 checkpoint tensors (incl. RNG), every validation score — the offline trainer is deterministic |
| validation online vs offline, update 0 / 30 / 60 | 0.444684 / 0.444858 / 0.448755 vs 0.444689 / 0.444844 / 0.448739 (Δ −5e-6 / +1.4e-5 / +1.6e-5; max per-subset Δ 5e-4) |
| checkpoint online vs offline | 80/298 tensors identical; model weights median rel diff 7.7e-4, max 1.6e-2 on `core_b` (zero-init B, still tiny after 60 updates) |
| fresh vLLM extraction vs 24K store | 63/64 rows bit-identical; the one differing row is short (172 tokens), rel max 8.9e-4, mean-abs rel 1.5 % |
| training time, 60 updates | online 245 s vs offline 215 s (+14 %); data wait per update ≈ equal (0.6–2.3 s both) |
| validation time, update 0 (600 rows, cold) | online 172 s vs offline 158 s |

Reading: generator training runs online end to end (vLLM serves, rows are extracted, cached, trained on, validated,
checkpointed). It is equivalent to the store path up to bf16 batch variance in extraction: a row extracted in a
different batch composition can differ by ≤ ~1e-3 relative (known since NEWMIX 2026-11-20,
`dflash_port/newmix/PROGRESS.md` "Online ≡ offline check"; mostly short rows). Since the offline trainer itself is
bit-deterministic, all online-vs-offline differences come from this extraction effect; it moves validation by
≤ 2e-5 after 60 updates. Online runs are therefore not bit-reproducible run to run (batch composition depends on
request timing) — record this as a property of online runs.

Not yet checked: throughput at scale (this smoke reads 24K-pool rows with a 120 GiB RAM cache; RSS reached 97 GiB in
60 updates as the cache filled), resume after killing the trainer / extractor mid-run, W&B / HF, long-run stability.
