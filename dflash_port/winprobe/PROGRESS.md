# WINPROBE progress

Dated log. [m] = measured, with source.

## 2026-12-03: plan and setup
- **Scope (user):** windows of 512 / 1,024 / 2,048 tokens from Nemotron thinking answers, at the end of the
  answer, the end of the thinking and random places. Compared in the target's hidden states, UltraBERT-150M and
  380M (window text alone and full text), and a learned up-projection: a TopK SAE at 2× and 4×. Data: 800 rows
  reused from the pilot. GPUs 4–7 only. Design in [PLAN.md](PLAN.md).
- [m] **UltraBERT setup:**
  - Downloaded to `models/ultrabert-{150m,380m}` (729 MB, 1.7 GB).
  - The remote code (`modeling_ultrabert.py`, identical for both sizes) imports only torch and transformers.
    Without FlashAttention it builds dense T×T masks.
  - transformers 5.16.1 with `trust_remote_code=True` works.
  - Both sizes fill "The capital of France is …" with "Paris" and return 25 hidden states. The tokenizer
    prepends `<|endoftext|>`.
  - A 32,768-token forward takes 0.4–0.5 s, with a 12 GB peak.
- [m] **Pilot data check:**
  - 2,400 rows, 600 per category, 7 duplicated prompts (deduplicated before sampling).
  - Answer length mean 7,804, median 4,850.
  - 98.8 % close `</think>`; 34 hit the cap; 13 loop.

## 2026-12-03: code, tests, stage runs
- **Code:** `scripts/dflash_port/winprobe/`: common, sae, prepare, extract_target, extract_ultrabert, train_sae
  (with `--smoke`), extract_sae, analyze, run_target.sh. Unit tests `tests/unit/scripts/test_winprobe.py`: 18 pass
  (CPU).
- [m] **Prepare** (`prepare.json`):
  - 2,400 pilot rows, 7 duplicated prompts dropped: 800 probe rows (200 per domain) and 1,593 train rows
    (12.55M answer tokens).
  - Probe median answer length: math 10,918, code 10,843, stem 2,459, chat 1,436. 10 probe rows have no `</think>`.
  - 13,424 windows.
  - Short share (window cut at the answer start):
    - end and rand: 1.8 % at 512, 8.2 % at 1,024, 30.1 % at 2,048;
    - think: 8.6 %, 27.8 %, 38.6 %.
  - In answers shorter than 2,048 tokens, rand1 = rand2 = end, so random windows are not independent there. Those
    pairs are excluded from retrieval (rule: full length and no overlap).
  - **Text check:** the text rebuilt from per-token bytes equals `tokenizer.decode` on all 800 probe rows.
- [m] **Target features** (4 shards, GPUs 4–7, 65–76 s each): [800, 18 windows, 6 layers, 2 pools, 4096] float32,
  max |x| 2,560. Existence pattern = windows table (0 mismatches of 14,400).
- [m] **UltraBERT-150M, full-answer mode:** 111 s; 13,424 windows; character-span coverage mean 1.003 (> 1 where a
  multi-byte character is split over two tokens), min 0.78, 0.01 % below 0.98. 2 windows reach into the truncated
  part (answers over 32,768 UltraBERT tokens).
- **SAE smoke** (L18, 8 rows, 29 steps): train, save and gate run end to end. FVU 0.89–0.90 after 29 steps,
  gate fails as expected.
- **Analysis dry run** on the target features (20 boots): runs in 3 min. Found:
  - last-token pooling at `end` and `think` reads a fixed token (`<|im_end|>` in 789 of 800 answers, the 11 capped
    ones end mid-text; `</think>` by construction): rows look alike (cosine 0.55 even across domains) and retrieval
    is near 4 %;
  - two method fixes, recorded as PLAN amendments.
- **Running:** SAE training L18 (GPU 4) and L34 (GPU 5); UltraBERT 150M window mode (GPU 5), 380M window then
  full-answer mode (GPU 7).
- [m] **UltraBERT, all four done:**
  - Window mode: 150M 249 s, 380M 261 s; coverage 1.000.
  - Full-answer mode: 150M 111 s, 380M 118 s; coverage mean 1.003, min 0.78, 0.01 % below 0.98; 2 windows reach
    into the truncated part.
- [m] **SAE training** (`sae/L{18,34}_train.jsonl`):
  - 2 epochs, ≈ 6,090 steps, 24.9M tokens each.
  - L18: 729 s at ≈ 34K tokens/s; 420 outlier tokens skipped (norm > 20× median).
  - L34: 1,166 s at ≈ 21K tokens/s; none skipped.
- [m] **SAE quality gate** (`sae/L{18,34}_eval.json`), held out: 100 probe rows (840,391 tokens) for FVU; 20
  probe rows × first 4,096 answer tokens for CE. Clean CE 0.258.

  | SAE | FVU | dead | CE with SAE | mean-ablation CE | recovered | gate |
  |---|---|---|---|---|---|---|
  | L18 2× | 0.376 | 0 | 0.879 | 9.933 | 0.936 | **fail** (FVU > 0.35) |
  | L18 4× | 0.353 | 0.04 % | 0.749 | 9.933 | 0.949 | **fail** (FVU > 0.35, by 0.003) |
  | L34 2× | 0.259 | 0 | 0.699 | 8.184 | 0.944 | pass |
  | L34 4× | 0.235 | 0.04 % | 0.566 | 8.184 | 0.961 | pass |
  | L18 2× / 4× random init | 0.895 / 0.881 | 0 | 8.74 / 8.28 | 9.933 | 0.12 / 0.17 | fail (control) |
  | L34 2× / 4× random init | 0.896 / 0.881 | 0 | 5.17 / 4.79 | 8.184 | 0.38 / 0.43 | fail (control) |

  - The L18 SAEs miss the FVU bar narrowly. They still recover 94–95 % of the CE gap, so as pre-registered their
    features are measured and labelled "gate fail (FVU)".
  - 4× beats 2× on both layers.
- [m] **SAE window features** (`feats/sae_shard*.npz`, GPUs 4–7, ≈ 100 s per shard).
- **Bonus (user): dense MLP up-projection.** Added as an alternative to the SAE because generator encoders have
  collapsed before.
  - Design: PLAN "Bonus up-projection": GELU MLP 4,096 → 8,192 → 4,096, trained by reconstruction.
  - Code: `sae.MLPUp`; `--kind mlp` in `train_sae.py` and `extract_sae.py`; `M` family in `analyze.py`. 19 unit
    tests pass.
  - GPU 3 smoke at the SAE lr 2·10⁻⁴: FVU 0.95 after 29 steps, so the full runs use 10⁻³.
  - Training L18 and L34 on GPU 3. Features are queued on GPUs 4–7 (`run_mlp_feats.sh`). The full analysis with
    T, U, S runs now; a final run adds M.
- **MLP run issue:** L18 and L34 started together on GPU 3, and L34 ran out of memory: two target models plus a long
  row do not fit on one GPU (log kept as `logs/mlp_L34_oom.log`). L18 continues: FVU 0.20 at step 200 with lr 10⁻³.
  L34 restarts on GPU 3 after L18's gate, with the same seed and so the same init.
- [m] **MLP training and gate** (`sae/L{18,34}_mlp_{train.jsonl,eval.json}`; GPU 3, lr 10⁻³, 2 epochs, ≈ 6,090 steps,
  24.9M tokens):
  - L18: 634 s; FVU 0.011; CE with MLP 0.261 vs clean 0.258; recovered 0.9996; **pass**.
  - L34: 1,043 s; FVU 0.018; recovered 0.9992; **pass**. Its running training FVU spiked to 0.17 around step 2,000
    and recovered to 0.06 by step 3,000.
  - Random-init controls: FVU 1.04, recovered −0.03 / −0.04.
  - The MLP rebuilds the state almost exactly, so its 8,192 features are close to a lossless re-encoding.
- [m] **MLP window features** (`feats/mlp_shard*.npz`, GPUs 4–7).
- **Analysis without M** (T, U, S; 200 boots, 100 subsamples): `results/` written at 08:56; superseded by the final
  run with M.
- **Paired contrasts** (`compare.py`): per-row retrieval hit rates, difference with a stratified paired bootstrap.
  The contrast list was fixed before the MLP results existed. Unit test: per-row hits average to the `retrieval`
  top-1 (20 tests pass).
- [m] **Final analysis** (T, U, S, M; 200 boots, 100 subsamples; `results/` at 09:40) and **paired contrasts**
  (`results/compare.csv`, 09:44). Headline numbers and tables are in `reporting/dflash/WINPROBE.md`. In short:
  - Mean-pooled windows find their own trace well above chance (≈ 1 %): `T-aux` mean adjacent end pairs 0.84 / 0.87 /
    0.94, random-place pairs 0.57 / 0.63 / 0.71 at 512 / 1,024 / 2,048. The last token does not (0.04–0.08).
  - UltraBERT ≈ target structure (CKA 0.86–0.88); 150M ≈ 380M; full-answer input helps 150M (+2 to +5 points).
  - Trained SAE L34 4× beats its input layer at random places (+7 / +12 / +15) and `T-aux` mean (+7 / +9 / +8).
  - Trained MLP: per-token almost lossless, but pooled features have PR 4–8 and retrieval below its input layer
    (L34 −10 to −20 points).
- **Post-hoc whitening check** (`whiten_check.py`, not pre-registered; decided after the MLP result): PCA-whiten each
  representation (top 256 components) and redo retrieval, to see whether the MLP's information is only hidden by
  repeated directions. The first attempt used a numpy SVD on CPU and finished no representation in 13 min; it was
  stopped and moved to a GPU Gram-matrix eigendecomposition (GPU 4).
- [m] **Whitened retrieval** (`results/whiten.csv`, GPU 4, ≈ 25 min):
  - The trained MLP's window means put 51 % / 60 % (L18 / L34) of their variance in one component; all others 3–17 %.
  - Random 1,024, raw → whitened:
    - `T-L34` 0.61 → 0.78; S34-4× 0.72 → 0.72; M34 0.51 → 0.75;
    - U150 full answer 0.68 → 0.85 (highest); `T-aux` mean 0.63 → 0.74.
  - The MLP keeps trace information, unevenly spread. The SAE's raw lead over the target disappears after
    whitening.
  - Report section "Post-hoc: whitened retrieval"; TL;DR updated.
- **Write-up:** `reporting/dflash/WINPROBE.md`. Pointers in AGENTS.md and the longhorizon ROADMAP.
- **Page** (user request): https://claude.ai/artifact/GDyMVtr32cteNiGWWyqEWd, dark theme.
  - Source: `reporting/dflash/pages/winprobe/index.html`.
  - Data: `data.json`, built from the results by `scripts/dflash_port/winprobe/build_page.py`.
  - Contents: raw → whitened retrieval dumbbells, window-position strip, retrieval grid by domain, place × length
    multiples, layer bars, domain/spread table, CKA matrix, paired-contrast grid, quality gate, variance bars,
    measured vs reading, limits.
