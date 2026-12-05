# TTSCMP: trained drafters on the drift page, and Test-Time Speculation as the baseline to beat (plan)

Started 2026-12-05. Rewritten 2026-12-05 06:00 UTC after a first-hand reading of the TTS paper (all 31 pages) and the
repo's protocol, design documents, update code and tests. The rewrite centres the plan on **reusing their repository**:
their server is the ground truth, their loss is vendored, and their tests and reference implementation are the oracles
for our version. Work items: `TODO.md`. Log: `PROGRESS.md`. Code: `scripts/dflash_port/ttscmp/`.

## 0. Requests and constraints

The user asked on 2026-12-05 for three things:

1. The LHTRAIN artifact. **Done:** https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z.
2. On the "Long-Horizon Drift Plan" page (https://claude.ai/artifact/N4C4f1pRH7sj56JaNfpw4e, source
   `reporting/dflash/pages/longhorizon/`), add every trained model to the chart in "Does the base drafter drift?"
   (base: orange; τ by answer position). Do this for NEWMIX and Nemotron.
3. **Test-Time Speculation** (TTS; Kumar, Sanghavi, Das; arXiv 2605.09329 v3; github avinkumarUT/test-time-speculation)
   applied and drawn as a **green-yellow dotted line**: the method to outperform.

The user's follow-up instructions:
- "get help from their setup-repo whenever we can. no need to reinvent the wheel".
- "what we do needs to be correctly implemented-smoke tested".
- Detailed PLAN, PROGRESS and TODO files.
- Commit regularly. Never push; the user pushes.

Local copies:
- Repo: `/workspace/yusuf/dyn-spec/external/tts/repo`, read-only. Its commit is in `../external/tts/logs/repo_sha.txt`.
- Paper: `external/tts/paper.pdf`.
- Their venv: `external/tts/venv`.
- License: Apache-2.0. Vendored code keeps their notice and names the commit.

## 1. What the drift page measures

`scripts/dflash_port/longhorizon/drift.py` works as follows:
- One HF target forward per row.
- The base z-lab drafter is run at anchors every 16th answer position.
- τ is the leading run of draft slots that equal the target's argmax, plus 1.
- τ is pooled per 1,024-token answer bin.

`refresh_eval.py` gives the same result for the base drafter (selftest, 2026-12-04).

**NEWMIX panel** (`data.drift`):
- 2,210 thinking answers (T 0.6) in `output/dflash-lora/longhorizon/evals_think`.
- Groups: newmix-test 600, newmix-validation 600, ood-v4 1,010.
- Its OOD answers are other samples than the release's OOD v4 answers (16 of 1,010 identical). So every model is
  re-scored on these rows (P1).

**Nemotron panel** (`data.drift_nemotron`):
- The rows are 2,400 pilot answers on `r0002-100k` train prompts.
- All 2,393 distinct prompts are in the Track A training set, so trained models cannot be shown on these rows.
- The trained-model curves use the held-out thinking test (600 rows), where all LHTRAIN models are already evaluated.
- The page keeps the base pilot curve and labels which rows each curve uses.

## 2. TTS, read first-hand

### 2.1 Paper

Method (§4.1, Algorithm 1):
- After every speculate–verify round, take one gradient step on the drafter, using the canvas that was just drafted
  and verified.
- The loss is Σ_k w_k · D(p_k ‖ q_k) over the C canvas positions, with p the target and q the drafter. w_k decreases
  with k and is "reused from the training codebase of each speculator".
- Equation (1) adds λ·KL(q_t ‖ q) as a regulariser.
- For EAGLE-3 the paper uses the LK loss: −Σ_k w_k log Σ_x min(p, q).
- The drafter resets at every request (§7, App. E.1).

Strided updates (§6.5, App. D):
- The update fires every S rounds and uses only that round's signal.
- It runs asynchronously on a side stream.
- S = 1 gives the highest AL (Table 11). S = 5–10 gives the best throughput.

Setup:
- Temperature 0, up to 32K new tokens.
- 32 sequences per benchmark (30 for AIME), drawn with a fixed seed.
- Hardware: 8× RTX PRO 6000.
- Benchmarks (App. B, Table 8):
  - AIME24 (MathArena I + II) and AIME25.
  - MATH-500, level 5 only.
  - OlympiadBench Math and Physics (English, text only).
  - GPQA◇.
  - TheoremQA.
  - LiveCodeBench v6, hard only.

Qwen3-8B + `z-lab/Qwen3-8B-DFlash-b16` (Table 1; S = 1). AL is DFlash → TTS:

| Benchmark | AL | Gain |
|---|---|---|
| AIME24 | 3.3 → 4.6 | +38.5 % |
| AIME25 | 3.1 → 4.2 (Table 11: 4.1) | +33.1 % |
| GPQA◇ | 3.2 → 4.7 | +47.3 % |
| LCB | 2.9 → 4.5 | +55.2 % |
| MATH-500 | 3.8 → 4.3 | +13.3 % |
| OlyBench-Math | 2.7 → 4.1 | +50.3 % |
| OlyBench-Phy | 2.8 → 4.3 | +53.1 % |
| TheoremQA | 3.5 → 4.3 | +22.8 % |

Gain by output length (Fig. 5):

| Benchmark | 0–10K | 10–20K | 20–30K |
|---|---|---|---|
| AIME24 | +15 % | +78 % | +183 % |
| LCB | +17 % | +123 % | +245 % |

Other results (context only):
- Tables 2 and 16: gains also on long-context-trained drafters (GPT-OSS EAGLE-3 long-context, LongSpec).
- Table 14: per-request TTS beats cross-request OSD at lr 1e-4.

### 2.2 Repository (what produced Table 1)

**Protocol** (`experiments/tts/README.md`, `run_bs1.py`):
- One request at a time (`--max-running-requests 1`), radix cache off.
- `--enable-deterministic-inference`, temperature 0, `max_new_tokens` 32,768.
- Thinking on in the chat template (`render_prompts.py`: `enable_thinking=True`).
- Arms `baseline` and `tts_s1`, one server per arm.
- Flags: `--speculative-dflash-tts-enable --speculative-dflash-tts-lr 1e-5 --speculative-dflash-tts-freq 1
  --speculative-tts-loss lk`.
- AL = completion tokens / verify rounds, bonus token included, which equals our τ, averaged over requests.

**Update** (`python/sglang/srt/speculative/dflash_tts.py`, `DFLASH_TTS_DESIGN.md`):

*Block layout*
- Block position 0 holds the bonus token; positions 1..B−1 are drafted.
- Draft position k is scored against target verify row k − 1, giving rows 0..B−2.
- The target verify rows come from the target run on the **drafted** block.
- Draft logits are `final_norm(hidden) @ lm_headᵀ`, with the target's head detached.

*Loss*
- `lk` (the default): −log Σ_x min(p, q), computed in fp32 (`tts_loss.lk_per_position`).
- `kl` (used in the batched LoRA runs, λ 0.9): λ·KL(p‖q) + (1−λ)·CE(q, argmax q). This regulariser differs from
  the paper's λ·KL(q_t‖q).
- Position weights: w = exp(−k/γ) with γ = 7, for k = 0..B−2. The loss is Σ w·ℓ / Σ w. Every drafted position counts;
  there is no acceptance mask (`compute_loss`, `_position_weights`).

*Trainable parameters*
- Every parameter the block forward uses: q/k/v (via `qkv_proj`), `q_norm`, `k_norm`, `o_proj`, the MLP, all layer
  norms and the final norm.
- `fc` and `hidden_norm` get no gradient.
- There is no embedding or head of the drafter's own; it uses the target's.

*Context K/V*
- Context K/V are constants of the update.
- Each committed token keeps the K/V projection of the weights current when it was appended ("stale").
- Tokens committed in a round are appended **before** that round's update.

*Step*
- `loss.backward()`, then the gradients are cast to fp32 onto **fp32 master** copies.
- Then `clip_grad_norm_(1.0)`, one `torch.optim.Adam(lr)` step (0.9 / 0.999 / 1e-8, no weight decay), and the masters
  are copied back into the bf16 weights (`_backward_and_step`, `_write_back_masters`).
- Updates below bf16 spacing accumulate in the masters.

*Lifecycle*
- At every prefill the weights, masters and Adam state are restored bit-exactly and the stride counter resets
  (`reset`).
- An update fires on rounds with `round_idx % S == 0`, starting at the first decode round.
- The update in the round where the request finishes is skipped.
- A non-finite update restores the pretrained weights.

**Tooling we reuse:**
- `--speculative-accept-log-dir`, which writes one file per request with `num_correct_drafts` per verify round.
- `examples/tts/accept_length_curve.py`, which bins AL by output length (Fig. 5).

**Tests** (`test/registered/spec/dflash_tts/`, no checkpoint or server needed):
- `test_tts_loss.py`: the loss vs a float64 formula.
- `test_dflash_tts.py`: the state, loss, weights, stride, reset, and fp32-master update vs a reference.
- `test_dflash_block_forward.py`: the block forward and gradients vs `reference_forward`, an independent float64
  implementation.
- `bf16_reference.py`.

### 2.3 Discrepancies, and what we follow

| Point | Paper | Repo | We follow |
|---|---|---|---|
| Loss for DFlash | KL + λ KL(q_t‖q) (Alg. 1); LK "for EAGLE-3" | `lk` default; bs = 1 protocol passes `lk` | **Repo** (`lk`): it is the code and protocol behind Table 1. `kl` as an optional arm |
| lr | not stated for bs = 1 (1e-4 for LoRA and the OSD comparison) | 1e-5 (`run_bs1.py --tts-lr`, server default) | **Repo** (1e-5) |
| Regulariser | KL(q_t‖q) | none in `lk`; self-CE in `kl` | Repo |
| Update target | the target's p on the canvas | the target's verify logits on the drafted block | Live: theirs. Harness: §3 T3 |

## 3. Strategy: reuse first, write only what our metric needs

| Need | Their part we reuse | What we write |
|---|---|---|
| Ground truth for TTS on Qwen3-8B + z-lab DFlash | Their SGLang fork **unchanged**: `run_bs1.py`, `render_prompts.py`, `benchmarks.py`, server flags, accept logs, `accept_length_curve.py` | A wrapper that adds `--speculative-accept-log-dir` (through `--extra-server-args`), local model paths and provenance |
| Their method is correct in our install | Their unit tests, run in their venv | nothing |
| TTS curves comparable to our drift curves (teacher-forced τ on fixed answers, 16-grid, same rows as every model) | **Vendored verbatim:** `lk_per_position`, `compute_loss` (lk + kl), `_position_weights`; the update follows `_backward_and_step` (fp32 masters, clip, Adam, write-back) | `tts_harness.py`: a block forward on our DFlash module names with a stale per-layer context K/V cache (follows `DFlashBlockForward.block_hidden`); the serving walk; grid scoring; reset per row |
| Our block forward and update are right | Their `reference_forward` (float64) and `DFlashBlockForward` and `DFlashTTSState` on a toy model, as oracles | Parity tests in `scripts/dflash_port/ttscmp/tests/`, run in their venv (our modules need only torch) |
| Our harness reproduces serving | Live accept logs and greedy answers from step P3 | Calibration: our harness on the same answers, round-by-round comparison |

Why not use only the live server for the page:
- The page's curves are teacher-forced τ on fixed T 0.6 answers, at a 16-token grid, on the same rows for every model.
- A live run generates new greedy answers, has another metric (AL per round), and cannot run our generator adapters.

So the line on the page comes from the harness, and the live runs prove the harness right. The live runs are also
shown as their own panel: a reproduction of Fig. 5 on our hardware.

## 4. Design decisions (mine; the user can override)

| # | Decision |
|---|---|
| T1 | **TTS arm = repo bs = 1 defaults:** full-weight, S = 1, lr 1e-5, `lk`, γ = 7, clip 1.0, fp32 masters + Adam (0.9, 0.999, 1e-8), no weight decay, reset per row, synchronous step (async only hides latency; same math) |
| T2 | **Serving walk in the harness.** Round r drafts at anchor a_r with the current weights W_r. Accept τ_r against the answer. Append context K/V of [a_r, a_r + τ_r) with W_r. One update. a_{r+1} = a_r + τ_r. The walk starts at the first answer position, the first decode round after prefill. There is no update in the row's last round (as the repo does) |
| T3 | **Update target.** *exact* (calibration only, greedy answers): the target forward on the drafted block [x_a, d_1..d_15] on top of a KV cache of the committed answer; rows 0..14 are p. *ref* (all teacher-forced rows): p = the target's logits at reference positions a..a+14, from the row's one target forward. The two agree up to and including the first rejected position; *ref* differs after it. P5 measures the gap on greedy answers. T 0.6 answers have no served trajectory, so *ref* is the only definition there |
| T4 | **Stale context K/V, incremental:** per layer, K/V of fc-projected target features with that layer's k_proj/v_proj/k_norm at append time. RoPE is applied at the absolute position (as in the serving cache) |
| T5 | **Metrics:** (a) **grid τ** = the page's metric: each grid anchor g in [a_r, a_r + τ_r) is scored with W_r and the cache of that moment (one no-grad block forward; g = a_r reuses the round's draft); (b) **walk AL** = answer tokens / rounds, binned by position like `accept_length_curve.py`. Curves and the paired bootstrap use (a) |
| T6 | **Models with TTS:** base (the line to beat). Optional: TTS on top of A2 and A5 (stack?), the TTS-LoRA mode (r16 α32 on q/o/gate_up/down, lr 1e-4, `kl` λ 0.9), TTS with `kl` |
| T7 | **Page:** one model selector in "Does the base drafter drift?". Base orange. TTS green-yellow dotted (#b5c800 light, #cfe23a dark). Trained models in LHTRAIN colours. Generators at P = 256 (P = 0 selectable). Nemotron: held-out test rows for all models plus the base pilot curve, labelled. Same TTS line on the LHTRAIN page |

## 5. Validation ladder (each step must pass before the next)

| # | Check | Pass criterion |
|---|---|---|
| V0 | Their unit tests in their venv: `test_tts_loss.py`, `test_dflash_tts.py`, `test_dflash_block_forward.py` | All PASS (proves the install and their code) |
| V1 | Live Qwen3-8B replication of Table 1: their `run_bs1.py`, baseline vs `tts_s1`, 7 benchmarks × 32 (GPQA if the gated set is accessible), with accept logs | Baseline AL within ±0.3 of Table 1; TTS gain of the same sign and comparable size (±⅓ of the paper's relative gain) per benchmark; Fig. 5 trend (gain grows with length) on AIME24 and LCB |
| V2 | Vendored loss = theirs: `compute_loss` and `lk_per_position` vs their `DFlashTTSState.compute_loss` and their float64 formula | max abs diff ≤ 1e-6 (fp32), both losses, random logits |
| V3 | Our block forward = theirs: our function on toy weights (random config, separate q/k/v and gate/up) vs their `reference_forward` (float64, after fusing to qkv/gate_up), forward and all gradients; plus vs their `DFlashBlockForward` | Relative error ≤ 1e-5 (fp32 toy) |
| V4 | Our update = theirs: one and five updates on the toy model vs `DFlashTTSState.step` (fp32 masters, bf16 weights) | Bit-equal bf16 weights, or ≤ 1 bf16 ulp |
| V5 | Harness with lr = 0 on 20 real rows: grid τ = the base model's grid τ from `refresh_eval.py`; also the block forward with cache vs our `_backbone_forward` logits at the same anchors | τ identical on ≥ 99.5 % of anchors (bf16 kernel ties); mean τ difference ≤ 0.002 |
| V6 | Harness baseline walk on the live baseline answers (V1) vs the live accept logs | Mean AL within ±2 %; round-by-round accept count equal on ≥ 95 % of rounds while the walks stay aligned |
| V7 | Harness TTS (*exact*) on the live TTS answers vs the live TTS accept logs; *ref* on the same answers | *exact*: AL per benchmark within ±5 % of live, the same length trend. *ref* vs *exact* gap recorded and stated on the page |

If V6 or V7 fails, the harness is fixed before any P6 run. If a gap cannot be closed (for example, bf16 drift between
the SGLang kernels and HF), it is measured and reported.

## 6. Phases

| Phase | What | GPUs | Output |
|---|---|---|---|
| P0 | This plan, TODO, PROGRESS; commit | — | docs |
| P1 | Drift-page rows (2,210; `--split lhnewmix/lhood`) for base, static102k, amb102k, A2, A1, A3, A4, A5; generators at P 0 and 256 (running since 05:24) | 8, ≈ 1 h | `output/dflash-lora/ttscmp/eval/<model>/<split>/` |
| P2 | Install their fork in `external/tts/venv` (`uv pip install ./repo/python[all]`); V0 | 0–1 | `external/tts/logs/` |
| P3 | Live runs (V1): render prompts (`render_prompts.py qwen3-8b`); `run_bs1.py --model qwen3-8b --target models/qwen3-8b --draft <z-lab local> --arms baseline,tts_s1` plus accept logs; one benchmark per GPU; Fig. 5 curves with `accept_length_curve.py` | 8, ≈ 2–4 h | `output/dflash-lora/ttscmp/live/` |
| P4 | Harness: `tts_vendor.py` (vendored), `tts_harness.py`; tests V2–V5 | 1 | code + test logs |
| P5 | Calibration V6/V7 on the live answers (all 7–8 benchmarks or a 64-row subset) | 2–8 | PROGRESS note, `ttscmp/calib/` |
| P6 | Full harness TTS (*ref*): thinking test 600 and OOD v4 1,010 (release answers, for the LHTRAIN page) and the 2,210 drift-page rows. Cost measured in P4; first guess 40–100 s per row, so ≈ 40–100 GPU-h, ≈ 5–12 h on 8 GPUs | 8 | `output/dflash-lora/ttscmp/eval/tts_base/` |
| P7 | Analysis: TTS cells and pairs (each model − TTS) in `lhtrain/analysis.py` and a drift-page summary; drift page + LHTRAIN page rebuilt and republished; `reporting/dflash/TTSCMP.md` | — | pages, report |
| P8 | Optional (T6): TTS on A2/A5; TTS-LoRA; `kl`; live runs of static adapters merged into the drafter (static102k, A2) with and without TTS, in their server | as free | — |

## 7. Paths

| What | Path |
|---|---|
| Their code, venv, install log | `/workspace/yusuf/dyn-spec/external/tts/{repo,venv,logs}` |
| Our code | `scripts/dflash_port/ttscmp/` (`eval_drift_rows.sh`, `tts_vendor.py`, `tts_harness.py`, `live/`, `tests/`) |
| Outputs | `output/dflash-lora/ttscmp/{eval,live,calib,logs}/` |
| Report | `reporting/dflash/TTSCMP.md` |
| Pages | `reporting/dflash/pages/{longhorizon,lhtrain}/` |

Live runs write provenance next to their outputs:
- the repo SHA,
- the server command lines,
- the local model paths with checkpoint SHA-256,
- the JSONL records.

## 8. Risks and open points

- **Teacher forcing on T 0.6 answers.** TTS adapts toward the target's distribution along a sampled answer. The
  greedy serving case is covered by V6/V7; the page states that the line is the harness version, validated against
  live serving.
- **Install.** Their fork pins torch 2.11 and flashinfer 0.6.11. If it does not build or run on the H100 / driver
  580 / CUDA 13 stack, fall back to their CPU-runnable tests (`TTS_TEST_DEV=cpu`) for V0, and do V2–V4 without the
  live run. V1, V6 and V7 would then be missing, and the report says so.
- **GPQA is gated.** Skip it if the cached HF login has no access. Do not change the token.
- **Cost.** A full-weight Adam step on ≈ 1 B parameters every round. If P6 exceeds ≈ 12 h on 8 GPUs, run the drift-page
  rows first (the user's chart), then test, then OOD.
- **Other users' GPUs.** Use only free GPUs; never touch other processes.

## 9. Resume after the reboot, with a deadline (2026-12-05 08:30 UTC; user's choice "B")

The machine rebooted at ~07:53 UTC and killed P3 (live) and P6 (harness). The user asked for everything to end in
10–11 h. At the measured rates the queue left was ~140 GPU-h (harness 19.2M answer tokens at 41 tok/s/GPU ≈ 130,
live ≈ 6–8, P5 ≈ 4) against ~84 available, so:

- **OOD v4 release dropped** (the same prompts as `lhood` with other answers; no page needs it).
- **GPUs 0–1: live** (`drive.py`, restartable; 27/32 AIME answers kept), then **P5** on the live answers.
- **GPUs 2–7: harness**, 6 shards, split order lhnewmix → test → lhood, **hard stop 18:15 UTC** (`--stop-at`);
  `lhood` is the split that gets cut.
- **Fused Adam** (`--fused-adam`, deviation from the authors' foreach Adam, ~+25–30 % rows/h): V4f checks it at the
  optimizer level (identical gradients: masters within 2.5e-6 of the update at lr 3e-3, ≤ 0.06 % of bf16 elements
  differ); V4f-e2e compares τ on 12 finished rows. Strict trajectory bit-parity no longer holds; on the 30K-parameter
  toy at lr 3e-3 single-ulp differences compound over 20 steps (most elements differ), as expected of chaotic
  trajectories.
- **Earlier rows kept**: the 245 lhnewmix rows (foreach Adam) are consolidated into `shard_prior.json`; every row
  records its optimizer.
- **Balanced shards** (`--balance`, longest-first by answer tokens; 6 × 0.892M lhnewmix tokens) processed in a fixed
  pseudo-random order, so a cut split is an unbiased subset; comparisons with other models are paired by row id.
- P7 (pages, report) after the stop.

**Revision 09:30 UTC:** fused Adam measured no faster in the walk (memory-bound step; PROGRESS 09:20) and two
processes per GPU no faster either, so the remaining rows use the authors' foreach Adam again and a shared work
queue (`--queue`), which GPUs 0–1 join after P5. Expected at the stop: lhnewmix complete, test ≈ 55–65 % (unbiased
subset, paired comparisons), lhood not reached.
