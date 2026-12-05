"""Test-Time Speculation (TTS) in the teacher-forced drift harness (TTSCMP, 2026-12-05).

The method is the authors' full-weight DFlash TTS (github.com/avinkumarUT/test-time-speculation, commit bee77c8;
`python/sglang/srt/speculative/dflash_tts.py`, `DFLASH_TTS_DESIGN.md`). Their loss and update are vendored in
`tts_vendor.py`. This file holds what our metric needs and their server does not do:

  * `ContextCache`: the drafter's context K/V of the committed positions, written per layer with the weights of the
    time they are appended and never rewritten (as their draft KV cache: "each cached token keeps the K/V projection
    that was current when it was appended").
  * `block_hidden`: the block forward of one anchor over that cache, written on our module names and following
    `DFlashBlockForward.block_hidden` (pre-norm layers, q/k norm, RoPE at absolute positions, non-causal attention
    over [cache | block], SwiGLU MLP, final norm).
  * `walk_row`: one answer walked as serving would walk it. Round r drafts at anchor a_r with the current weights,
    accepts τ_r against the target's argmax, appends the context K/V of [a_r, a_r + τ_r) with the same weights, takes
    one update (stride S) and moves to a_r + τ_r. The walk starts at the first answer position (the first decode
    round after prefill) with the pretrained weights; no update in a round whose block reaches past the row (the
    repo skips the update of the round in which the request finishes).
  * Update target: "ref" = the target's logits at the reference positions a..a+14 (one target forward per row);
    "exact" (greedy answers only, calibration) = the target run on the drafted block over a KV cache of the answer,
    as their verify pass.
  * Metrics: grid τ at anchors every 16th answer position (the drift page's metric, `refresh_eval.py`), each scored
    with the weights and cache the walk has when it passes the anchor; and the walk's own acceptance length
    (tokens / rounds, as `accept_length_curve.py`), binned by answer position.

Commands:
    python tts_harness.py run   --split lhnewmix --shard 0 --nshards 8 --out output/dflash-lora/ttscmp/eval/tts_base
    python tts_harness.py run   ... --lr 0          # V5: must equal the base model's grid τ
    python tts_harness.py run   ... --no-update     # the frozen drafter walked like serving (V6)
    python tts_harness.py merge --out ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/dflash_port/lhtrain"))
sys.path.insert(0, str(ROOT / "scripts/dflash_port/longhorizon"))

from tts_vendor import TTSConfig, TTSUpdater, compute_loss, total_loss  # noqa: E402

BLOCK = 16
BIN = 1024
THINK_END = 151668


# ----------------------------------------------------------------------------------------------------- the model
def rope(x, cos, sin):
    """Neox RoPE on [n, heads, d] with cos/sin [n, d] (= HF `apply_rotary_pos_emb`, SGLang `forward_native`)."""
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def rope_tables(drafter, positions, like):
    cos, sin = drafter.rotary_emb(like, positions[None])
    return cos[0], sin[0]


class ContextCache:
    """Per layer K [kv_heads, T, d] (k_norm + RoPE applied) and V [kv_heads, T, d] of the committed positions."""

    def __init__(self, drafter, fc_out):
        self.drafter, self.fc_out = drafter, fc_out  # fc_out: [T, hidden], fc + hidden_norm (never trained)
        attn = drafter.layers[0].self_attn
        self.kvh, self.d = attn.k_proj.out_features // attn.head_dim, attn.head_dim
        T = fc_out.shape[0]
        n = len(drafter.layers)
        self.k = torch.empty(n, self.kvh, T, self.d, dtype=fc_out.dtype, device=fc_out.device)
        self.v = torch.empty_like(self.k)
        self.length = 0

    @torch.no_grad()
    def append(self, start, end):
        """Write positions [start, end) with the current weights (start must equal the cached length)."""
        if start != self.length:
            raise ValueError(f"cache holds {self.length} positions, append starts at {start}")
        if end <= start:
            return
        x = self.fc_out[start:end]
        pos = torch.arange(start, end, device=x.device)
        cos, sin = rope_tables(self.drafter, pos, x)
        for i, layer in enumerate(self.drafter.layers):
            attn = layer.self_attn
            k = attn.k_norm(attn.k_proj(x).view(end - start, self.kvh, self.d))
            v = attn.v_proj(x).view(end - start, self.kvh, self.d)
            self.k[i, :, start:end] = rope(k, cos, sin).transpose(0, 1)
            self.v[i, :, start:end] = v.transpose(0, 1)
        self.length = end


def block_hidden(drafter, cache, ids_t, anchor, upto=None):
    """Final-norm hidden states [16, hidden] of the block at `anchor` over cache positions [0, upto or anchor).

    Slot 0 holds the token at `anchor`, slots 1..15 the mask token; positions anchor..anchor+15 (RoPE). Follows
    `DFlashBlockForward.block_hidden` (their SGLang module) on our modules; grads flow when enabled."""
    upto = anchor if upto is None else upto
    dev = ids_t.device
    toks = torch.full((BLOCK,), drafter.mask_token_id, dtype=torch.long, device=dev)
    toks[0] = ids_t[anchor]
    h = drafter.embed_tokens(toks)
    pos = torch.arange(anchor, anchor + BLOCK, device=dev)
    cos, sin = rope_tables(drafter, pos, h)
    n = BLOCK
    for i, layer in enumerate(drafter.layers):
        attn = layer.self_attn
        hd = attn.head_dim
        x = layer.input_layernorm(h)
        q = attn.q_norm(attn.q_proj(x).view(n, -1, hd))
        k = attn.k_norm(attn.k_proj(x).view(n, -1, hd))
        v = attn.v_proj(x).view(n, -1, hd)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        keys = torch.cat([cache.k[i, :, :upto], k.transpose(0, 1)], dim=1)
        vals = torch.cat([cache.v[i, :, :upto], v.transpose(0, 1)], dim=1)
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], keys[None], vals[None], is_causal=False,
                                             scale=attn.scaling, enable_gqa=q.shape[1] != k.shape[1])
        h = h + attn.o_proj(out[0].transpose(0, 1).reshape(n, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return drafter.norm(h)


def trainable_parameters(drafter):
    """What the repo's block forward reaches: every decoder-layer parameter and the final norm (not fc, hidden_norm,
    the embedding or the heads, which belong to the target)."""
    return [p for p in drafter.layers.parameters()] + [p for p in drafter.norm.parameters()]


# ----------------------------------------------------------------------------------------------------- one row
def target_rows(drafter, last_states, start, end):
    """Target logits for positions [start, end) ("ref"): verifier_lm_head(verifier_norm(layer-36 state))."""
    with torch.no_grad():
        return drafter.verifier_lm_head(drafter.verifier_norm(last_states[start:end]))


def target_argmax(drafter, last_states, chunk=2048):
    out = []
    for s in range(0, last_states.shape[0], chunk):
        out.append(target_rows(drafter, last_states, s, s + chunk).argmax(-1))
    return torch.cat(out)


def accept(draft_tok, tgt_arg, anchor, T):
    """τ = 1 + leading run of slots k = 1..min(15, T-1-anchor) with draft argmax == target argmax at anchor+k-1."""
    m = min(BLOCK - 1, T - 1 - anchor)
    if m <= 0:
        return 1
    ok = (draft_tok[1:1 + m] == tgt_arg[anchor:anchor + m]).int()
    return 1 + int(ok.cumprod(0).sum())


def walk_row(drafter, updater, cfg, states, ids, prompt_len, *, update=True, target_mode="ref", exact_fn=None):
    """Walk one row. Returns (grid answer positions, grid τ, rounds [(answer pos, τ, updated)]).

    Updates run without a per-round host sync; if any update of the row was non-finite, the row is walked again with
    the authors' eager check (a non-finite update restores the pretrained weights)."""
    out = _walk_row(drafter, updater, cfg, states, ids, prompt_len, update=update, target_mode=target_mode,
                    exact_fn=exact_fn, eager_check=False)
    if updater is not None and update and not updater.all_finite():
        print("non-finite update: re-walking the row with the eager check", flush=True)
        out = _walk_row(drafter, updater, cfg, states, ids, prompt_len, update=update, target_mode=target_mode,
                        exact_fn=exact_fn, eager_check=True)
    return out


def _walk_row(drafter, updater, cfg, states, ids, prompt_len, *, update, target_mode, exact_fn, eager_check):
    dev = states.device
    T = len(ids)
    ids_t = torch.tensor(ids, device=dev)
    with torch.no_grad():
        fc_out = drafter.hidden_norm(drafter.fc(states[:, :5].reshape(T, -1)))
    last = states[:, 5]
    tgt_arg = target_argmax(drafter, last)
    lm_w = drafter.lm_head.weight
    grid = np.arange(prompt_len, T - BLOCK + 1, BLOCK)
    grid_tau = np.zeros(len(grid))
    gi = 0  # next grid anchor to score
    if updater is not None:
        updater.reset()
    cache = ContextCache(drafter, fc_out)
    cache.append(0, prompt_len)  # prefill: the prompt with the pretrained weights
    a, r = prompt_len, 0
    rounds = []
    while a < T - 1:
        fire = update and updater is not None and (r % max(1, cfg.freq)) == 0 and a + BLOCK <= T
        with torch.set_grad_enabled(fire):
            hid = block_hidden(drafter, cache, ids_t, a)
        with torch.no_grad():
            draft_tok = (hid.detach() @ lm_w.T).argmax(-1)
        tau = accept(draft_tok, tgt_arg, a, T)
        cache.append(a, min(a + tau, T))
        # Grid anchors the walk passes in this round, scored with this round's weights (before the update).
        while gi < len(grid) and grid[gi] < a + tau:
            g = int(grid[gi])
            if g == a:
                grid_tau[gi] = tau
            else:
                with torch.no_grad():
                    h_g = block_hidden(drafter, cache, ids_t, g)
                    grid_tau[gi] = accept((h_g @ lm_w.T).argmax(-1), tgt_arg, g, T)
            gi += 1
        if fire:
            if target_mode == "ref":
                rows = target_rows(drafter, last, a, a + BLOCK)  # row k predicts position a+k+1
            else:
                rows = exact_fn(a, draft_tok)
            div, ce = compute_loss(cfg, draft_hidden=hid[None], target_logits=rows, lm_head_weight=lm_w)
            updater.backward_and_step(total_loss(cfg, div, ce), eager_check=eager_check)
        rounds.append((a - prompt_len, tau, fire))
        a += tau
        r += 1
    return grid - prompt_len, grid_tau, rounds


# ------------------------------------------------------------------------------------------------ exact verify
class ExactVerifier:
    """The target's verify logits for a drafted block, as their verify pass computes them ("exact").

    One target forward over the whole answer keeps every layer's K/V; a block at anchor a is verified on top of the
    K/V of positions < a (the committed answer; on a greedy answer the committed tokens are the answer's tokens).
    Returns logits [16, vocab] for tokens [x_a, d_1..d_15] at positions a..a+15; row k predicts position a+k+1."""

    def __init__(self, target, ids, device):
        from transformers import DynamicCache  # noqa: PLC0415

        self.DynamicCache, self.target = DynamicCache, target
        self.ids = torch.tensor(ids, device=device)
        with torch.no_grad():
            out = target.model(input_ids=self.ids[None], use_cache=True)  # no head over the answer
        self.kv = [(layer.keys, layer.values) for layer in out.past_key_values.layers]

    @torch.no_grad()
    def __call__(self, a, draft_tok):
        block = draft_tok.clone()
        block[0] = self.ids[a]
        cache = self.DynamicCache([(k[:, :, :a], v[:, :, :a]) for k, v in self.kv], config=self.target.config)
        pos = torch.arange(a, a + BLOCK, device=block.device)
        out = self.target(input_ids=block[None], position_ids=pos[None], cache_position=pos, past_key_values=cache,
                          use_cache=True)
        return out.logits[0]


def load_rows_any(split):
    """`refresh_eval.load_rows`, or the answers of a live run: "live:<run_dir>:<arm>" (outputs/*__<arm>.jsonl from
    `live/run_live.py`): (rid, benchmark, prompt + answer ids, prompt length)."""
    if not split.startswith("live:"):
        import refresh_eval as rev  # noqa: PLC0415

        return rev.load_rows(split)
    _, run_dir, arm = split.split(":")
    rows = []
    for f in sorted(Path(run_dir).glob(f"outputs/*__{arm}.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("output_ids") and r.get("prompt_ids_match"):
                rows.append((r["rid"], f.name.split("__")[0], r["prompt_ids"] + r["output_ids"], len(r["prompt_ids"])))
    return sorted(rows, key=lambda r: (r[1], r[0]))


# --------------------------------------------------------------------------------------------------------- run
def _bins(pos, taus, keep):
    out = {}
    for b in np.unique(pos[keep] // BIN):
        m = keep & (pos // BIN == b)
        out[str(int(b) * BIN)] = [float(taus[m].sum()), int(m.sum())]
    return out


def _walk_bins(rounds):
    out = {}
    for p, tau, _ in rounds:
        cur = out.setdefault(str(p // BIN * BIN), [0, 0])
        cur[0] += tau
        cur[1] += 1
    return out


def variant_name(args):
    if args.no_update:
        return "tts-frozen" if args.target_mode == "ref" else "tts-frozen-exact"
    name = f"tts-{args.loss}-lr{args.lr:g}-s{args.freq}"
    return name if args.target_mode == "ref" else f"{name}-exact"


class OffloadedTarget:
    """The target kept in pinned CPU memory and put on the GPU only for the prefill of a row (TTSCMP 2026-12-05:
    two harness processes per GPU; the walk itself never uses the target in ref mode). Use as a context manager:
    the weights are copied in under an exclusive per-GPU file lock (one prefill per GPU at a time, so two processes
    never hold two targets), and released (pointed back at the CPU copies, cache emptied) on exit."""

    def __init__(self, device, lock_path):
        import fcntl  # noqa: PLC0415

        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        import refresh_eval as rev  # noqa: PLC0415

        self.fcntl, self.device, self.lock_path = fcntl, device, lock_path
        self.model = AutoModelForCausalLM.from_pretrained(rev.TARGET, dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").eval()
        self.tensors = [*self.model.parameters(), *self.model.buffers()]
        for t in self.tensors:
            t.data = t.data.pin_memory()
        self.cpu = [t.data for t in self.tensors]
        self._fd = None

    def __enter__(self):
        self._fd = open(self.lock_path, "w")
        self.fcntl.flock(self._fd, self.fcntl.LOCK_EX)
        for t, c in zip(self.tensors, self.cpu):
            t.data = c.to(self.device, non_blocking=True)
        torch.cuda.synchronize()
        return self.model

    def __exit__(self, *exc):
        for t, c in zip(self.tensors, self.cpu):
            t.data = c
        torch.cuda.empty_cache()
        self.fcntl.flock(self._fd, self.fcntl.LOCK_UN)
        self._fd.close()
        return False


def balanced_shard(rows, run_dir, shard, nshards):
    """This shard's rows under a greedy longest-first split by answer length (deterministic, same in every
    process), over the rows not already in `run_dir/shard_prior.json` (rows finished by an earlier sharding,
    consolidated by `prior` below). Processing order within the shard: a fixed pseudo-random order (SHA-1 of the
    row id), so rows cut by `--stop-at` leave an unbiased subset of the split (the split order is by category)."""
    prior = run_dir / "shard_prior.json"
    done = {r["id"] for r in json.loads(prior.read_text())["rows"]} if prior.exists() else set()
    todo = [r for r in rows if r[0] not in done]
    load, owner = [0] * nshards, {}
    for r in sorted(todo, key=lambda r: (-(len(r[2]) - r[3]), r[1], r[0])):
        s = min(range(nshards), key=lambda i: (load[i], i))
        load[s] += len(r[2]) - r[3]
        owner[r[0]] = s
    mine = [r for r in todo if owner[r[0]] == shard]
    return sorted(mine, key=lambda r: hashlib.sha1(str(r[0]).encode()).hexdigest())


def prior(args):
    """Consolidate the partial / shard files of an earlier sharding of one run directory (`--dir`) into
    `shard_prior.json` (merged by `merge` like any shard; `--balance` runs skip its rows). The old files are kept,
    renamed to `.old_<name>`."""
    d = Path(args.dir)
    files = sorted(d.glob(".partial_shard*.json")) + sorted(d.glob("shard[0-9]*.json"))
    recs = []
    for f in files:
        data = json.loads(f.read_text())
        recs += data if isinstance(data, list) else data["rows"]
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids)), "duplicate rows across shards"
    earlier = []
    if (d / "shard_prior.json").exists():  # a second restart: merge into it (its old file kept as .old_prior_N.json)
        old = d / "shard_prior.json"
        earlier = json.loads(old.read_text())["rows"]
        k = len(list(d.glob(".old_prior_*.json")))
        old.rename(d / f".old_prior_{k}.json")
    recs = earlier + recs
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids)), "duplicate rows across prior and shards"
    meta = {"label": d.name.split("_", 1)[1], "kind": "tts", "P": 0, "mode": d.name.split("_", 1)[1], "source": "own",
            "split": d.parent.name, "shard": "prior", "rows": len(recs), "bin": BIN, "anchor_grid": BLOCK,
            "note": f"consolidated from {[f.name for f in files]} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})"}
    bins = {"all": {}, "reasoning": {}}
    import refresh_eval as rev  # noqa: PLC0415

    for r in recs:
        for key in bins:
            rev._merge_bins(bins[key], r["bins"][key])  # noqa: SLF001
    (d / "shard_prior.json").write_text(json.dumps({"meta": meta, "bins": bins, "rows": recs}))
    k = len(list(d.glob(".old_prior_*.json")))  # 0 on the first consolidation
    for f in files:
        f.rename(d / f".old{k or ''}_{f.name.lstrip('.')}")
    print(f"{d}: {len(recs)} rows from {len(files)} files -> shard_prior.json")


def run(args):
    import refresh_eval as rev  # noqa: PLC0415

    device = "cuda"
    out = Path(args.out)
    split_dir = args.split if not args.split.startswith("live:") else "live_" + args.split.split(":")[2]
    dst = out / split_dir / f"P0_{variant_name(args)}" / f"shard{args.shard}.json"
    if dst.exists():
        print("done already")
        return
    if args.stop_at and time.time() >= args.stop_at:
        print(f"stop time passed before {args.split} shard {args.shard}: skipped", flush=True)
        return
    rows = load_rows_any(args.split)
    if args.queue:  # shared queue: every worker walks the whole split in one fixed order and claims rows
        prior_f = dst.parent / "shard_prior.json"
        done0 = {r["id"] for r in json.loads(prior_f.read_text())["rows"]} if prior_f.exists() else set()
        rows = sorted((r for r in rows if r[0] not in done0), key=lambda r: hashlib.sha1(str(r[0]).encode()).hexdigest())
        claims = dst.parent / f".claims_{args.queue}"
        claims.mkdir(parents=True, exist_ok=True)
    elif args.balance:
        rows = balanced_shard(rows, dst.parent, args.shard, args.nshards)
    else:
        rows = rows[args.shard::args.nshards]
    if args.categories:  # e.g. live benchmarks for P5
        keep = set(args.categories.split(","))
        rows = [r for r in rows if r[1] in keep]
    if args.max_resp:  # smoke tests only: short answers
        rows = [r for r in rows if len(r[2]) - r[3] <= args.max_resp]
    if args.limit:
        rows = rows[: args.limit]
    model = rev.Drafter(args.run, device)
    if model.kind != "base":
        raise NotImplementedError("TTS on adapter runs: P8")
    drafter = model.drafter
    drafter.eval()
    for p in drafter.parameters():
        p.requires_grad_(False)
    params = trainable_parameters(drafter)
    for p in params:
        p.requires_grad_(True)
    cfg = TTSConfig(lr=args.lr, tts_loss=args.loss, tts_lambda=args.lam, freq=args.freq, pos_weight_gamma=args.gamma,
                    grad_clip=args.clip, fused_adam=args.fused_adam)
    optimizer = "Adam fp32 masters (torch.optim.Adam, fused)" if args.fused_adam else \
        "Adam fp32 masters (torch.optim.Adam)"
    updater = None if args.no_update else TTSUpdater(cfg, params)
    if args.offload_target:
        if args.target_mode == "exact":
            raise SystemExit("--offload-target: ref mode only (exact verify needs the target in the walk)")
        offload = OffloadedTarget(device, f"/tmp/tts_harness_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'x')}.lock")
        target = None
    else:
        offload, target = None, rev.load_target(device)
    sha = rev.git_sha()
    partial = dst.parent / f".partial_shard{args.shard}.json"
    recs = json.loads(partial.read_text()) if partial.exists() else []
    done = {r["id"] for r in recs}
    t0, new = time.time(), 0
    stopped = False
    for k, (rid, cat, ids, plen) in enumerate(rows, 1):
        if rid in done:
            continue
        if args.stop_at and time.time() >= args.stop_at:
            stopped = True
            print(f"shard {args.shard}: stop time reached after {len(recs)}/{len(rows)} rows", flush=True)
            break
        if args.queue:
            try:
                os.close(os.open(claims / hashlib.sha1(str(rid).encode()).hexdigest(), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue  # another worker has it
        ids = [int(x) for x in ids]
        if offload is not None:
            with offload as tgt:
                states = rev.target_states(tgt, ids, device)
        else:
            states = rev.target_states(target, ids, device)
        tr = time.time()
        nf0 = 0 if updater is None else updater.nonfinite_ct
        exact_fn = ExactVerifier(target, ids, device) if args.target_mode == "exact" else None
        pos, taus, rounds = walk_row(drafter, updater, cfg, states, ids, plen, update=not args.no_update,
                                     target_mode=args.target_mode, exact_fn=exact_fn)
        del exact_fn
        resp = ids[plen:]
        think_end = resp.index(THINK_END) + 1 if THINK_END in resp else len(resp)
        allm = np.ones(len(pos), bool)
        reason = pos + BLOCK <= think_end
        recs.append({"id": rid, "category": cat, "prompt_length": plen, "resp_len": len(resp),
                     "think_end": think_end, "tau_sum": float(taus.sum()), "blocks": len(taus),
                     "bins": {"all": _bins(pos, taus, allm), "reasoning": _bins(pos, taus, reason)},
                     **({"walk_taus": [t for _, t, _ in rounds]} if args.split.startswith("live:") else {}),
                     "walk": {"rounds": len(rounds), "tokens": int(sum(t for _, t, _ in rounds)),
                              "updates": int(sum(f for _, _, f in rounds)), "bins": _walk_bins(rounds)},
                     "nonfinite_updates": 0 if updater is None else updater.nonfinite_ct - nf0,
                     **({} if updater is None else {"optimizer": optimizer}),
                     "seconds": round(time.time() - tr, 2)})
        del states
        new += 1
        partial.parent.mkdir(parents=True, exist_ok=True)  # every row (2026-12-05: restarts lose at most one row)
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(recs))
        tmp.replace(partial)
        if new % 5 == 0 or args.verbose:
            w = recs[-1]["walk"]
            print(f"shard {args.shard}: {k}/{len(rows)} rows, {time.time() - t0:.0f}s; last: len {len(resp)}, "
                  f"grid τ {taus.mean():.3f}, walk AL {w['tokens'] / max(1, w['rounds']):.3f}, "
                  f"{recs[-1]['seconds']}s", flush=True)
    bins = {"all": {}, "reasoning": {}}
    for r in recs:
        for key in bins:
            rev._merge_bins(bins[key], r["bins"][key])  # noqa: SLF001
    meta = {"run": args.run, "label": variant_name(args), "kind": "tts", "arm": None, "condition": None, "P": 0,
            "mode": variant_name(args), "source": "own", "split": args.split, "shard": args.shard,
            "nshards": args.nshards, "balance": args.balance, "rows_assigned": len(rows), "stopped_early": stopped,
            "limit": args.limit, "max_resp": args.max_resp, "rows": len(recs), "git_sha": sha, "bin": BIN,
            "window": None, "anchor_grid": BLOCK,
            "tts": {"lr": cfg.lr, "loss": cfg.tts_loss, "lambda": cfg.tts_lambda, "freq": cfg.freq,
                    "gamma": cfg.pos_weight_gamma, "clip": cfg.grad_clip, "update": not args.no_update,
                    "target_mode": args.target_mode, "optimizer": optimizer,
                    "source": "avinkumarUT/test-time-speculation@bee77c8 (vendored, tts_vendor.py)"}}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"meta": meta, "bins": bins, "rows": recs}))
    partial.unlink(missing_ok=True)
    tau = sum(r["tau_sum"] for r in recs) / max(1, sum(r["blocks"] for r in recs))
    al = sum(r["walk"]["tokens"] for r in recs) / max(1, sum(r["walk"]["rounds"] for r in recs))
    print(f"{variant_name(args)}: {len(recs)} rows, grid tau {tau:.4f}, walk AL {al:.4f} -> {dst} "
          f"({time.time() - t0:.0f}s)")


def merge(args):
    import refresh_eval as rev  # noqa: PLC0415

    rev.merge(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "merge", "prior"])
    ap.add_argument("--dir", help="prior: the run directory (<out>/<split>/P0_<variant>)")
    ap.add_argument("--categories", default="", help="run: only rows of these categories (comma-separated)")
    ap.add_argument("--queue", default="", help="shared work queue: claim tag (same for all workers of one launch); "
                    "--shard is then the worker id; rows in shard_prior.json are skipped")
    ap.add_argument("--offload-target", action="store_true",
                    help="target in pinned CPU memory, on the GPU only for each row's prefill (per-GPU lock)")
    ap.add_argument("--fused-adam", action="store_true", help="torch.optim.Adam(fused=True); see tts_vendor")
    ap.add_argument("--balance", action="store_true", help="greedy longest-first shards; skips shard_prior.json rows")
    ap.add_argument("--stop-at", type=float, default=0, help="unix time: stop taking rows, write what is done")
    ap.add_argument("--run", default="base")
    ap.add_argument("--split", default="test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-resp", type=int, default=0, help="smoke tests: only rows with at most this many answer tokens")
    ap.add_argument("--out", help="run / merge: the output root")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--loss", choices=["lk", "kl"], default="lk")
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--freq", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--target-mode", choices=["ref", "exact"], default="ref")
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    {"run": run, "merge": merge, "prior": prior}[a.cmd](a)


if __name__ == "__main__":
    main()
