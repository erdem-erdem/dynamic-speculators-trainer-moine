# Storage and activation stores (inventory, 2026-12-04)

Living document: update it when a store is filled, published, moved or deleted. Numbers come from each store's
`MANIFEST.json` / `fills/*.json` unless marked *estimate*. Sizes are decimal (1 TB = 10¹² bytes).

## 1. Disk on this box

| Mount | Size | Used | Free | Notes |
|---|---:|---:|---:|---|
| `/workspace` (BeeGFS, **shared**) | 56 TB | 33 TB | **24 TB** | Shared with the other box: the full-data AMB run (`amb_full`) writes checkpoints and summaries here. All stores, datasets and runs live here. |
| `/` (local NVMe overlay) | 1.8 TB | 0.34 TB | 1.4 TB | Local, fast. Good for transient online-extraction files. |
| `/dev/shm` (tmpfs, RAM) | 256 GB | 0 | 256 GB | Fastest option for online extraction's per-request files. |
| Host RAM | 2.0 TB | | | 224 CPU threads, 8 × H100 80 GB. |

Activation stores take **10.58 TB** of the 33 TB used (§3). The rest is datasets, models, checkpoints and run outputs,
not itemised here (`du` on BeeGFS takes minutes per TB).

## 2. What an activation store is

- **Purpose:** the target's (Qwen3-8B) hidden states for every token of stored rows (prompt + target answer). Training
  and teacher-forced evaluation can then run without a vLLM extractor, and many runs share one copy.
- **Writer:** `scripts/dflash_port/fill_store.sh <recipe> --gpu N [--port P] --compare 32 [--ood <ood dir>]`. It starts
  a vLLM extractor (`launch_vllm.py train`, provenance in `<store>/provenance/vllm`) and extracts every train,
  validation and test row of the recipe. `--compare 32` re-extracts 32 rows directly through vLLM (the online ≡
  offline check, recorded in `fills/<time>.json`). Reruns extract only missing entries.
- **Content-addressed** (`src/speculators/generator/activation_store.py`):
  - File = `<2 hex>/<sha256(identity + kind + token ids)>.safetensors`.
  - Any recipe with the same target, revision, layers and dtype finds the same row in any store that holds it.
  - `identity.json` (target, revision, layers, dtype) and `extractor.json` (vLLM build, target weights sha) guard
    against mixing entries from different models or extractors.
- **Two entries per row:**

  | Entry | Content | Size |
  |---|---|---|
  | full | `hidden_states` [seq, 6, 4096] bf16 (target layers 2, 10, 18, 26, 34, 36) + `token_ids` [seq] int64 | **49,160 B per token** |
  | summary | `summary` [20,480] fp32: the last **prompt** token, layers 2–34 concatenated (the generator's condition today) | 82,000 B per row |

- **Other files:** `MANIFEST.json` (every file's bytes + sha256, written by `push_store.py`), `fills/` (one record per
  fill: rows, seconds, tokens, recipe, git SHA, compare result, vLLM provenance), `hub.json` (HF copy, if published).
- **Re-extraction is not bit-identical.** The compare records show summary max |Δ| = 4.0 (fp32 summary over 20,480
  dims) and, for NEWMIX, hidden max |Δ| = 26 (bf16 batch-variance outliers). amb_full measured 63 of 64 rows
  bit-identical. A store rebuilt by re-extraction is equivalent but not byte-equal, so runs trained on it are not
  bit-reproducible against runs on the original. **Restoring from HF is byte-exact** (manifest sha256).

## 3. Inventory: live stores (all `output/dflash-lora/`, identity Qwen3-8B @ b968826d, layers 2/10/18/26/34/36, bf16, vLLM 0.31.0)

| Store | Size | Rows (full entries) | Tokens | Data source | Filled | Fill time (1 GPU) | HF copy | Used by |
|---|---:|---:|---:|---|---|---|---|---|
| `activation-store-4k` | 0.36 TB | 5,350 | 8.9M (+0.13M OOD v2) | `eagle3-qwen3-8b-trajectories-v1` r0002-100k, M0 job: subset 00000 of math / code / stem / chat (train + validation) + test / donor validation rows; OOD v2 (150 rows) | 2026-11-09 | 670 s (+92 s OOD) | **public** `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-4k` @ 63cdc4df | M0 arms (`common.yaml` default store); QUICKSTART smoke |
| `activation-store-math10k` | 0.97 TB | 11,237 | 20.8M (+0.2M OOD v3) | r0002-100k, math-00000…00009 train + eval subsets (math10k/eval_splits.json); OOD v3 (240 rows) | 2026-11-10 | 1,330 s (+16 s) | **public** `…-math10k` @ db676e0b | `math10k/` (5 recipes) |
| `activation-store-mix24k` | 1.73 TB | 25,240 | 42.7M (+0.2M OOD v3) | r0002-100k, subsets 00000…00005 of 4 categories (6K each) + eval rows; OOD v3 | 2026-11-10 | 2,900 s (+16 s) | **public** `…-mix24k` @ d638d564 | `mix24k/`, `abl24k/` (14), `gendiag/` (10) |
| `activation-store-newmix24k` | 1.53 TB | 27,410 | 37.7M (+0.83M OOD v4) | `dyn-spec-qwen3-8b-trajectories-v2` **n0001-102k** (NEWMIX, 6 domains: math, code, science, chat, roleplay, formal), subsets 00000…00003 (24,000 train) + 200 + 200 eval rows per domain (`newmix/eval_splits.json`); OOD v4 (1,010) | 2026-11-20 (GPU 0) | 2,318 s (+53 s) | **public** `…-newmix24k` @ dee6e7f1 | NEWMIX 24K arms (`newmix/`, `newmix/xeval/`), `backbones/` (21 + 2 probes), the AMB / full-FT 24K comparison, `amb_full` offline smoke |
| `activation-store-newmix100k` | **5.99 TB** | 105,410 | 149.1M (+0.83M OOD v4) | n0001-102k, subsets 00000…00016 (102,000 train) + the same eval rows; OOD v4 | 2026-11-20 (GPU 1, in parallel with 24K) | 8,578 s (+49 s) | **none** (`hub.json` absent) | NEWMIX 102K arms (`newmix/`), `amb_rank/` (16 recipes) |
| **Total** | **10.58 TB** | | | | | | | |

**Measured fill speed:** newmix100k extracted 149M tokens in 8,578 s on one H100, i.e. **17.4K tokens/s and
0.85 GB/s of writes per GPU**. Two lanes ran at the same time (24K at 16.3K tok/s), so BeeGFS sustained at least
1.65 GB/s.

**Overlap:** `newmix24k` ⊂ `newmix100k`. 54,831 of its 54,837 files are also in the 100K store, because the store
is content-addressed and the 24K rows are the first 4 subsets of the 100K pool. The 6 extra files are metadata.

### Deleted store (record kept)

| Store | Size when live | Rows | Tokens | Data source | Filled | Fill time | Record |
|---|---:|---:|---:|---|---|---|---|
| `activation-store-mix100k` | ≈ 8 TB (estimate: 166M tokens × 49 KB) | 101,000 + 240 OOD v3 | 166.4M | r0002-100k, all 25 train subsets of 4 categories | 2026-11-14 | 10,941 s | `output/dflash-lora/deleted-store-records/activation-store-mix100k/` (identity, extractor, fills, provenance; no tensors) |

Used by `mix100k/` (2 recipes, static r512). No HF copy. Recreate by re-extraction (§5).

### Other caches

| Path | Size | What | Owner / note |
|---|---:|---|---|
| `output/dflash-lora/summary-cache/5e6818f7…` | 91 GB | persistent prompt summaries (`persistent_summaries.py`) of an online run, last written 2026-11-29 | most likely the **full-data AMB run (`amb_full`) on the other box**; do not touch while it runs |
| `summary-cache/648ac837…`, `6d54ac4e…`, `7ecfcd1d…`, `b469557c…` | 7.0 / 6.7 / 7.0 / 0.3 GB | summaries of earlier online smokes / runs (2026-11-17 … 2026-12-02) | rebuilt automatically when missing |
| `output/dflash-lora/store-fill/` | 138 MB | logs and resolved recipes of each fill | keep (provenance) |

## 4. Space that could be reclaimed (nothing deleted; each line needs the user's go)

| Action | Frees | Risk / cost |
|---|---:|---|
| Delete `newmix24k`, point its ~40 recipes at `newmix100k` (`activation_store.path` + `provenance_dir`) | 1.53 TB | Same bytes for the same rows (content-addressed), so none to the data. The recipe edits change the resolved paths in run records; the HF copy stays. |
| Delete `4k`, `math10k`, `mix24k` (all on HF, public, manifest-verified) | 3.06 TB | Restore is byte-exact by HF download (§5), ~1 h per TB at typical HF speeds. |
| Publish `newmix100k` to HF (private) first, then it could be deleted when needed | 5.99 TB | The upload itself takes hours. Without an HF copy, deleting it means a 2.4 h re-extraction on 1 GPU (less on several) that is not byte-identical. |

The first two lines would take free space from 24 TB to ≈ 28.6 TB with no data loss.

## 5. How to recreate a store

**A. Byte-exact, from HF** (4k, math10k, mix24k, newmix24k):
```bash
.venv/bin/hf download erdem-erdem/dyn-spec-dflash-store-qwen3-8b-<name> --repo-type dataset \
  --revision <sha from the table> --local-dir output/dflash-lora/activation-store-<name>
.venv/bin/python scripts/dflash_port/push_store.py verify output/dflash-lora/activation-store-<name>   # re-hashes vs MANIFEST.json
```
For the 4K store, `scripts/dflash_port/setup.sh --fetch-store 63cdc4df4f26233cecfbd986351368e77a7bffb5` does both.

**B. Re-extraction** (any store; the only way for newmix100k and mix100k today). Equivalent but not byte-identical (§2):

| Store | Command(s) | Time on 1 H100 (measured) |
|---|---|---|
| 4k | `scripts/dflash_port/fill_store.sh examples/dflash-lora/m0/generator.yaml --gpu 0 --compare 32` then `… --compare 0 --ood output/dflash-lora/ood-v2` | 13 min |
| math10k | `fill_store.sh examples/dflash-lora/math10k/generator.yaml --gpu 0 --compare 32` then `--ood output/dflash-lora/ood-v3` | 22 min |
| mix24k | `fill_store.sh examples/dflash-lora/mix24k/generator.yaml --gpu 0 --compare 32` then `--ood output/dflash-lora/ood-v3` | 49 min |
| mix100k | `fill_store.sh examples/dflash-lora/mix100k/static_kl_r512.yaml --gpu 0 --compare 32` then `--ood output/dflash-lora/ood-v3` | 3.0 h |
| newmix24k | `scripts/dflash_port/newmix/fill_stores.sh 24k` (GPU 0, port 8000; both steps, OOD v4) | 39 min |
| newmix100k | `scripts/dflash_port/newmix/fill_stores.sh 100k` (GPU 1, port 8001) | 2.4 h |

Prerequisites: the trajectory release on disk (`datasets/eagle3-qwen3-8b-trajectories-v1` for r0002 stores,
`datasets/dyn-spec-qwen3-8b-trajectories-v2` n0001-102k for NEWMIX), `models/qwen3-8b` at the pinned revision, and
`.venv-vllm`. The fill writes new extraction provenance. `extractor.json` must match the existing one, or the store
refuses to mix entries (use a fresh path).

## 6. Thinking data (t0001-nemotron-100k): what a store would cost

Train set: 100,000 rows, **782.9M tokens** (prompt 29.3M + thinking 672.2M + answer 81.4M). Eval sets: 15.0M tokens.

| Variant | Bytes / token | Train | + eval | Fits in 24 TB free? |
|---|---:|---:|---:|---|
| Raw, today's format (6 layers bf16 + ids) | 49,160 | **38.5 TB** | +0.74 TB | no |
| Raw, 5 aux layers only (no layer 36) | 40,968 | 32.1 TB | | no |
| Raw, answers capped at 8K tokens | 49,160 | 24.8 TB | | no |
| fp8 instead of bf16 (6 layers) | 24,584 | 19.2 TB | | barely; changes the inputs |
| **Projected** (drafter context after `fc` + `hidden_norm`, plus layer 36), see §7 | 16,392 | **12.8 TB** | eval raw: 0.74 TB | yes (≈ 10 TB left) |
| Raw, stratified 25K-row subset | 49,160 | 9.6 TB | | yes |

Per domain (raw format): math 16.0, code 14.3, stem 4.9, chat 3.3 TB. The mean row is 385 MB raw.

*Estimate* of fill time: at the measured 17.4K tok/s per GPU (short rows; long rows prefill more slowly),
783M tokens take ≈ 1.6–2.5 h on 8 GPUs. Writes are 6.8 GB/s raw or 2.3 GB/s projected at full speed, and BeeGFS
has been seen to sustain ≥ 1.65 GB/s, so the projected store is likely write-bound at ≈ 2–3 h.

## 7. The "projected" store, explained

What the DFlash drafter does with the target's states (`src/speculators/models/dflash/core.py:122–130, 418–419`):

```
target layers 2, 10, 18, 26, 34  →  concat (20,480 dims per token)
        →  fc: Linear(20,480 → 4,096, no bias)  →  hidden_norm (RMSNorm)  →  context, 4,096 dims per token
        →  every drafter layer projects this context with its k_proj / v_proj (where the LoRA sits)
target layer 36  →  verifier_norm + lm_head  →  the teacher distribution p for the KL loss
```

- `fc` and `hidden_norm` are frozen in every LoRA / generator arm. The adapters attach only to
  q/k/v/o/gate/up/down (`ADAPTER_MODULES`, `config.py:13`), and those sit **after** this step.
- So for these arms the five aux layers matter only through `hidden_norm(fc(concat))`. Storing that 4,096-dim
  result (8,192 B in bf16) instead of the five raw layers (40,960 B) loses nothing the drafter can see.
- Layer 36 (8,192 B) is still needed for the teacher, plus 8 B of token id.
- 49,160 B → 16,392 B per token: **3.0× smaller**.

What it costs:
1. **A bit-identity check** before use: training from projected states must match training from raw states
   exactly on 32 rows. The projection must run with the same dtype and kernel as the trainer; if the trainer computes
   `fc` under bf16 autocast, the store must too.
2. **The store is tied to the drafter checkpoint** (its `fc` and `hidden_norm` weights). A different drafter, or
   an arm that trains `fc` (the full fine-tune does), cannot use it. Its identity must include the drafter
   revision.
3. **Per-layer analyses can't use it.** GENDIAG / WINPROBE-style probes of single layers and the current condition
   (aux layers 2–34 concatenated, 20,480 dims) need raw layers.
   - **Consequence for the chosen trailing-window mean condition:** either condition on the window mean of the
     projected context (4,096 dims, exactly what the drafter sees), or store the raw aux-layer window means at fixed
     points as small side entries. At one 20,480-dim fp32 vector per 256 tokens, that is ≈ 2.4 MB per row ≈ 0.24 TB
     for 100K, which keeps the raw-layer condition.
4. New code: a projected-store writer (the extractor's output passes through the frozen `fc` + norm before saving),
   the reader path in the trainer, and the check in point 1. *Estimate:* a day of work including tests.
