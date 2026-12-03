# WINPROBE: what do context windows of long thinking answers hold? (plan, 2026-12-03)

Working record: this PLAN (design, fixed before results), [TODO.md](TODO.md) (checklist),
[PROGRESS.md](PROGRESS.md) (dated log, measurements with sources). Parent: `dflash_port/longhorizon/ROADMAP.md`.

## Goal

Atomic checks that describe the information in windows of Qwen3-8B thinking answers on Nemotron prompts. No
generator, no drafter, no training of either. Two questions (user, 2026-12-03):

1. **Windows:** how do windows of 512, 1,024 and 2,048 tokens differ (between domains, between rows of one domain,
   between places in one trace) when taken from the end of the answer, from the end of the thinking, and from
   random places?
2. **Representations:** how do those differences look in
   - (a) the target's hidden states (Qwen3-8B),
   - (b) two encoder models, `dmis-lab/UltraBERT-150M` and `dmis-lab/UltraBERT-380M`, and how the two differ,
   - (c) a learned up-projection that takes the target's hidden states as input, at 2× and 4× width?

Out of scope here: incremental refresh, LoRA-bank mixing, drafter-error inputs, window-reading generators and a
position-only baseline. They are parked in `reporting/dflash/FUTURE_DIRECTIONS.md` §4.

## Decisions (user, 2026-12-03)

| Item | Decision |
|---|---|
| Data | reuse the Nemotron thinking pilot (`output/dflash-lora/longhorizon/pilot_nemotron/`); 200 rows per domain |
| Window places | end of the answer, end of the thinking (`</think>`), and random places |
| Encoder input | both: the window text alone, and the full text with pooling over the window's positions |
| Up-projection | B: per-token sparse autoencoder (TopK) on the target's hidden states, widths 2× and 4× |
| GPUs | 4, 5, 6, 7 only |

## Data

- **Source:** 2,400 Nemotron thinking answers.
  - Prompts: `r0002-100k` train split, 600 per category (math, code, stem, chat).
  - Sampling: T 0.6, top-p 0.95, top-k 20, min-p 0, 32K cap.
  - Length: median 4,850 tokens, mean 7,804.
  - 98.8 % close `</think>`; 34 hit the cap; 13 loop.
- **Deduplication:** the pilot has 7 duplicated prompts. Keep the lowest id per prompt before sampling.
- **Probe set:** 200 rows per category, seed 20261203, so 800 rows. All measurements use these rows.
- **SAE training set:** all other deduplicated pilot rows (≈ 1,593), sharing no prompt with the probe set. About
  12M answer tokens.
- Cap and loop rows are kept and flagged. Rows without `</think>` have no thinking-end window. Every table reports
  its n.

## Windows

Positions are counted in Qwen tokens of the answer, 0 … L − 1. A window of length k that ends at e covers
[max(0, e − k), e).

| Place | End e | Notes |
|---|---|---|
| `end` | L | the very end. The text after `</think>` (≈ 500–900 tokens) is the final reply, so short windows here are mostly reply |
| `think` | position of `</think>` + 1 | end of the reasoning; missing when `</think>` is absent |
| `rand1`, `rand2` | drawn per row from [min(L, k_max), L] with a seed from the row id | two independent random places |
| `end-prev`, `think-prev` | e − k | the window just before `end` / `think`; used only for retrieval |

- **Lengths:** k ∈ {512, 1,024, 2,048}. For each place, the three lengths share the same end, so they are nested.
- **Short windows:** a window cut at the answer start (e < k) is flagged short. It stays in the main metrics, and
  each table reports the short share per domain.
- **Retrieval pairs:** (end, end-prev), (think, think-prev), (rand1, rand2). A pair counts only when both windows
  have the full length k and do not overlap.

## Representations

Every representation is a vector per window.

| Id | Model | Input | Layers | Pooling |
|---|---|---|---|---|
| `T` | Qwen3-8B (HF transformers, bf16, SDPA). Same extraction as `longhorizon/drift.py`, checked against the vLLM store (cos ≥ 0.9997) | prompt + answer, one forward pass | decoder-layer outputs 2, 10, 18, 26, 34, 36 | mean over the window; last token of the window |
| `T-aux` | same | same | 2, 10, 18, 26, 34 concatenated (20,480 dims, the generator's input type) | mean; last |
| `U150-win`, `U380-win` | UltraBERT 150M / 380M (bf16, SDPA, remote code read) | the window's Qwen tokens decoded to text | hidden states 12, 18, 24 | mean over non-special tokens |
| `U150-ctx`, `U380-ctx` | same | prompt + answer decoded to text, left-truncated to 32,768 UltraBERT tokens | 12, 18, 24 | mean over the UltraBERT tokens inside the window's character span |
| `S{L}-{2x,4x}` | TopK SAE encoder on `T` layer L ∈ {18, 34}, widths 8,192 (2×) and 16,384 (4×) | per-token target state | 18, 34 | mean of the sparse codes over the window; last token |
| `S{L}-{2x,4x}-rand` | same architecture at its random initialization (control: width and sparsity without learning) | same | same | same |
| `M{L}-2x`, `M{L}-2x-rand` | dense MLP up-projection (bonus, below), trained and random-init | per-token target state | 18, 34 | mean; last |

**Encoder text:** Qwen token ids decoded with special tokens kept as text, so `<think>` and the chat template are
visible to the encoder. For `-ctx`, a window's character span is [len(decode(ids[:s])), len(decode(ids[:e]))),
mapped through UltraBERT's offset mapping.

### Up-projection (B): TopK sparse autoencoder

- **Input:** a token's target state x at layer L, standardized per dimension with mean and std from the SAE training
  tokens (Qwen3 has a few massive-activation dimensions).
- **Encoder:** z = TopK(ReLU(W_enc(x̃ − b_dec) + b_enc)), k = 64 active latents.
- **Decoder:** x̂ = W_dec z + b_dec. Decoder columns are kept at unit norm.
- **Width:** m = 2 × 4,096 = 8,192 or 4 × 4,096 = 16,384. Four SAEs: layers {18, 34} × widths {2×, 4×}.
- **Loss:** MSE on x̃, plus an AuxK term (k_aux = 256) on latents dead for more than 2M tokens, weight 1/32.
- **Init:** W_dec random unit columns, W_enc = W_decᵀ, b = 0.
- **Training:**
  - answer tokens of the SAE training rows, streamed from target forwards through a shuffle buffer of
    ≥ 262,144 tokens;
  - batch 4,096 tokens, Adam, lr 2·10⁻⁴ with linear warm-up of 200 steps;
  - 2 epochs, about 24M tokens.
  - The two layers train in parallel on two GPUs; each GPU trains both widths on the same token stream.
- **Quality gate**, on held-out tokens from the probe rows:
  - fraction of variance unexplained (FVU) on x̃;
  - share of dead latents;
  - next-token CE of the target with layer L replaced by the destandardized x̂, against the clean CE and a
    mean-ablation CE.
  - **Gate:** FVU < 0.35 and a CE gap below 50 % of the mean-ablation gap. A failing SAE is reported as such, and its
    window features are still measured, labelled.

### Bonus up-projection (user, 2026-12-03): dense MLP

- **Why:** generator encoders have collapsed several times in past trainings. The user asked for a simple, robust
  up-projection that trains without special care, as an alternative to the SAE.
- **Model** (`sae.MLPUp`): per token, h = GELU(W₁x̃ + b₁) ∈ R^8,192 (2×), x̂ = W₂h + b₂. Trained by reconstruction
  (MSE on x̃, reported as FVU), so h must keep the input's information and cannot collapse. No sparsity, no dead-unit
  handling, no decoder normalization.
- **Training:** same layers (18, 34), token stream, outlier rule, batch, epochs, warm-up and decay as the SAE.
  Adam lr 10⁻³: the SAE's 2·10⁻⁴ is slow for dense layers (FVU 0.95 after the 29-step smoke).
- **GPU:** 3, by the user's permission for this training only. Feature extraction on GPUs 4–7.
- **Gate and features:** same gate as the SAE. Features are h pooled by mean and last token: `M{18,34}-2x`, plus the
  random-init control `M{18,34}-2x-rand`. In the main table and the CKA matrix.

## Measurements

Each (representation, place, k) gives one vector per row.

- **Preprocessing:**
  - standardize each dimension over all windows of that representation (all places and lengths together), so
    places and lengths are compared on one scale;
  - drop dimensions with zero variance.
- **Similarity:** cosine.

| Id | Question | Measure |
|---|---|---|
| M1 | Do domains differ? | η²: between-domain sum of squares over total, with a bootstrap CI over rows (stratified, 200 resamples) |
| M2 | Can the domain be read? | nearest-centroid accuracy, 5-fold stratified CV (chance 25 %) |
| M3 | How alike are windows? | mean cosine between different rows of one domain, and between domains |
| M4 | How many directions do rows within a domain vary in? | participation ratio (Σλ)²/Σλ² of the within-domain-centered covariance (domains pooled) |
| M5 | Does a window identify its own trace? | over each retrieval pair, within a domain, with each side centered by its domain mean: top-1 and mean reciprocal rank (MRR), both directions averaged; chance = mean 1/n_d; Wilson CI on top-1 |
| M6 | What do longer windows add? | same-row cosine between lengths (512–1,024, 1,024–2,048, 512–2,048) at one place, centered by domain, against different-row pairs |
| M7 | Do the representations agree? | debiased linear CKA between representations on the same windows, for every place × k, with a bootstrap CI over rows |

**Main table:**
- `T-aux` mean and last, `T` L18 and L34 mean;
- `U150-win`, `U150-ctx`, `U380-win`, `U380-ctx` at layer 24;
- all `S` and `S-rand`.

Every layer goes to the CSV appendix.

## Validation

**Unit tests** (`tests/unit/scripts/test_winprobe.py`, CPU):
- window bounds, nesting, short flags and the retrieval-pair rule;
- character-span mapping, and that decoded spans equal the window text;
- mean and last pooling against an explicit loop;
- SAE: TopK keeps exactly k, decoder unit norm, reconstructs a planted sparse dictionary;
- metrics on synthetic data with a known answer:
  - η² of planted class means;
  - retrieval = 1 for identical pairs and ≈ chance for independent noise;
  - CKA(X, X) = 1, CKA is invariant to rotation and isotropic scaling, and CKA of independent noise ≈ 0;
  - participation ratio of a rank-r isotropic set = r.

**Run checks:**
- the target extraction reproduces the `drift.py` states on 2 rows;
- UltraBERT fills the mask in "The capital of France is …" with "Paris" for both sizes (done 2026-12-03);
- each window's encoder token span decodes to the window's text, checked on every window, with the mismatch rate
  reported;
- the SAE quality gate.

## Compute and layout

- **GPUs:** 4–7 only.
  - Target pass over 800 rows: 4 shards, about 10 min.
  - UltraBERT, 2 models × 2 modes: about 5 min.
  - SAE training: 2 GPUs, about 1–2 h.
  - SAE window pass: about 10 min.
- **Code:** `scripts/dflash_port/winprobe/`: `common.py` (selection, windows, pooling, metrics), `sae.py`,
  `extract_target.py`, `extract_ultrabert.py`, `train_sae.py`, `extract_sae.py`, `analyze.py`, and one `run_*.sh`
  per stage.
- **Outputs:** `output/dflash-lora/winprobe/`: `rows.parquet`, `windows.parquet`, `feats/<rep>.npz`, `sae/`,
  `results/` (CSV + `summary.json`).
- **Report:** `reporting/dflash/WINPROBE.md` when the results are in.

## Amendments (dated; made before any SAE or UltraBERT result was read)

- **2026-12-03, M1 CI.** The percentile bootstrap of η² is biased upward: resampled duplicates inflate the
  between-domain term, and in the target dry run the point estimate sat at the low edge of the percentile interval.
  M1 now reports the basic (reverse-percentile) bootstrap interval [2θ̂ − q97.5, 2θ̂ − q2.5].
- **2026-12-03, M6.** For last-token pooling, nested windows at one place share their last token, so the same-row
  cosine across lengths is 1 by construction. M6 is reported for mean pooling only.
- **2026-12-03, M7 range.** Bootstrapping with duplicated rows biases the unbiased HSIC. M7 reports an 80 % subsample
  range (100 draws without replacement) for rand1, end and think at k = 1,024. This is a stability range, not a CI.
- **2026-12-03, target check.** `extract_target.py` calls `drift.target_states` directly, so the planned "reproduces
  drift.py" check holds by construction. The existence pattern of the stored features was checked against
  `windows.parquet` instead: 0 mismatches over 14,400 row × window cells.

## Post-hoc additions (made after results were read; labelled post hoc in the report)

- **2026-12-03, whitened retrieval** (`whiten_check.py`). Decided after seeing the MLP's pooled PR of 4–8. Each main
  representation is PCA-whitened (top 256 components, unit variance, fit on all of its windows), and M5 is redone at
  1,024 and 2,048. It is not a substitute for the pre-registered metrics and has no paired contrasts. Result: it
  changes the reading of the SAE (raw lead over its input layer gone) and of the MLP (recovers to its input layer).
