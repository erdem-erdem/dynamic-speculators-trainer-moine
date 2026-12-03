"""Drift check (2026-12-02): does the base DFlash drafter's teacher-forced acceptance fall with response position?

For each row (prompt + Qwen3-8B thinking answer, up to 40,960 tokens): one target forward in HF transformers
(bf16, SDPA) with hooks on the outputs of decoder layers 1/9/17/25/33/35 (= store layer ids 2/10/18/26/34/36:
5 drafter aux states + the verifier's last state, before the final norm), then the z-lab drafter's own
`_backbone_forward` at anchors on a fixed grid: every 16th response position (density 1/16 as the offline eval,
deterministic instead of random). Per block: accepted length = leading run of draft slots 1..15 equal to the
target's argmax + 1 (vLLM convention, = `compute_accepted_length_counts`).

    drift.py check --store-entry FILE      HF hidden states vs a stored entry (same tokens), and τ from both
    drift.py run --gen DIR --group newmix-test --shard I --nshards N --out DIR
    drift.py summarize --out DIR

Output per shard: blocks.parquet rows (id, category, anchor position in the response, response length, tau).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import speculators.models.dflash.core as dcore

ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / "models/qwen3-8b"
DRAFTER = ROOT / "output/dflash-drafters/z-lab-qwen3-8b-dflash-b16/9b41424b7109f9c5413454f481b09a82b85333f4"
LAYERS = [2, 10, 18, 26, 34, 36]
BLOCK = 16
CHUNK = 512  # anchors per drafter call


def load_target(device):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    return m


def target_states(model, ids, device):
    """[T, 6, 4096] bf16: outputs of decoder layers (id - 1) for the store layer ids."""
    got = {}
    hooks = [model.model.layers[i - 1].register_forward_hook(
        lambda mod, inp, out, i=i: got.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0]))
        for i in LAYERS]
    try:
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([got[i] for i in LAYERS], dim=1)


def load_drafter(device):
    from speculators.convert.entrypoints import maybe_convert_external_checkpoint
    from speculators.model import SpeculatorModel

    source = maybe_convert_external_checkpoint(str(DRAFTER), verifier=str(TARGET))
    config = SpeculatorModel.config_class.from_pretrained(source)
    config.speculators_config.verifier.name_or_path = str(TARGET)
    config.transformer_layer_config._attn_implementation = "simple_flex_attention"  # noqa: SLF001
    d = SpeculatorModel.from_pretrained(source, config=config, dtype=torch.bfloat16)
    return d.to(device).requires_grad_(False).eval()


def block_taus(drafter, states, ids, prompt_len, device):
    """Accepted length per anchor on the grid prompt_len, prompt_len+16, ... (blocks fully inside the sequence)."""
    T = len(ids)
    anchors = np.arange(prompt_len, T - BLOCK + 1, BLOCK)
    if len(anchors) == 0:
        return anchors, np.array([]), np.array([])
    hs = states[:, :5].reshape(1, T, -1).to(device)
    last = states[:, 5].unsqueeze(0).to(device)
    input_ids = torch.tensor([ids], device=device)
    loss_mask = torch.zeros(1, T, dtype=torch.long, device=device)
    loss_mask[:, prompt_len:] = 1
    doc = torch.zeros(1, T, dtype=torch.long, device=device)
    taus, confs = [], []
    orig = dcore.select_anchors
    try:
        for s in range(0, len(anchors), CHUNK):
            a = torch.tensor(anchors[s:s + CHUNK], device=device)
            dcore.select_anchors = lambda lm, n, bs, a=a: (a, torch.ones_like(a, dtype=torch.bool))
            with torch.no_grad():
                _, logits, targets, mask, _ = drafter._backbone_forward(  # noqa: SLF001
                    hs, input_ids, loss_mask, last, doc, max_anchors=len(a))
            correct = (logits.argmax(-1) == targets.argmax(-1)).reshape(-1, BLOCK)[:, 1:]
            valid = mask.bool().reshape(-1, BLOCK)[:, 1:]
            run = torch.logical_and(correct, valid).float().cumprod(-1).sum(-1) + 1
            # target confidence: mean top-1 probability of the verifier over the 15 draft slots (content difficulty)
            conf = torch.softmax(targets.float(), -1).amax(-1).reshape(-1, BLOCK)[:, 1:].mean(-1)
            taus.append(run.cpu().numpy())
            confs.append(conf.cpu().numpy())
    finally:
        dcore.select_anchors = orig
    return anchors - prompt_len, np.concatenate(taus), np.concatenate(confs)


def check(args):
    """HF extraction vs stored vLLM entries (same tokens): per-layer agreement and τ from both, over N entries."""
    from safetensors.torch import load_file

    dev = "cuda"
    files = sorted(Path(args.store_entry).parent.parent.glob("*/*.safetensors"))[: 4 * args.n] if args.n > 1 else [Path(args.store_entry)]
    model, drafter = load_target(dev), load_drafter(dev)
    a_hf, a_st, same, cos = [], [], [], {i: [] for i in LAYERS}
    for f in files:
        e = load_file(f)
        if "token_ids" not in e or "hidden_states" not in e:
            continue
        ids = e["token_ids"].tolist()
        hits = [i + 4 for i in range(len(ids) - 3) if ids[i:i + 4] == [151667, 271, 151668, 271]]
        if not hits:
            continue
        p = max(hits)
        hf = target_states(model, ids, dev)
        st = e["hidden_states"].to(dev)
        for j, layer in enumerate(LAYERS):
            cos[layer].append(torch.nn.functional.cosine_similarity(hf[:, j].float(), st[:, j].float(), dim=-1).mean().item())
        _, t_hf, _ = block_taus(drafter, hf, ids, p, dev)
        _, t_st, _ = block_taus(drafter, st, ids, p, dev)
        a_hf.append(t_hf); a_st.append(t_st); same.append((t_hf == t_st).mean())
        if len(a_hf) >= args.n:
            break
    t_hf, t_st = np.concatenate(a_hf), np.concatenate(a_st)
    for layer in LAYERS:
        print(f"layer {layer}: mean cos {np.mean(cos[layer]):.6f}")
    d = t_hf - t_st
    print(f"rows {len(a_hf)} blocks {len(t_hf)}: tau HF {t_hf.mean():.4f}  tau store {t_st.mean():.4f}  "
          f"diff {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})  identical blocks {(d == 0).mean():.3f}")


def run(args):
    dev = "cuda"
    gen = Path(args.gen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"blocks_shard{args.shard}.parquet"
    if dst.exists():
        print("done already")
        return
    prompts = pd.read_parquet(gen / "prompts.parquet")
    resp = pd.concat([pd.read_parquet(p, columns=["id", "token_ids", "finish_reason"])
                      for p in sorted(gen.glob("responses_shard*.parquet"))])
    rows = prompts.merge(resp, on="id")
    rows = rows[rows.group.isin(args.group.split(","))].sort_values("id").reset_index(drop=True)
    rows = rows.iloc[args.shard::args.nshards]
    model, drafter = load_target(dev), load_drafter(dev)
    recs, t0 = [], time.time()
    for k, r in enumerate(rows.itertuples(index=False), 1):
        ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
        states = target_states(model, ids, dev)
        pos, taus, confs = block_taus(drafter, states, ids, r.prompt_tokens, dev)
        think_end = r.token_ids.tolist().index(151668) + 1 if 151668 in list(r.token_ids) else len(r.token_ids)
        del states
        recs.append(pd.DataFrame({"id": r.id, "group": r.group, "category": r.category, "pos": pos.astype(np.int32),
                                  "resp_len": len(r.token_ids), "think_end": think_end,
                                  "tau": taus.astype(np.float32), "tconf": confs.astype(np.float32)}))
        if k % 10 == 0:
            print(f"shard {args.shard}: {k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    pd.concat(recs).to_parquet(dst, index=False)
    print(f"shard {args.shard}: done {len(rows)} rows {time.time() - t0:.0f}s")


def summarize(args):
    """τ (and the target's own top-1 confidence) by response-position bin.

    Reasoning blocks (block inside the thinking trace) and answer blocks (after `</think>`) are separated: the answer
    is a short summary at the end of every row and would otherwise mix a phase effect into the position effect.
    Curves: pooled, per eval set, per domain / OOD subset, and on fixed row sets (rows whose reasoning reaches H:
    the same rows in every bin, no survivorship). Per-row OLS slope of τ on position inside the reasoning, from 2K on (after the warm-up).
    """
    out = Path(args.out)
    b = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("blocks_shard*.parquet"))], ignore_index=True)
    b["bin"] = (b.pos // args.bin) * args.bin
    b["set"] = b.group.map(lambda g: "newmix" if g.startswith("newmix") else "ood" if g.startswith("ood") else g)
    b["phase"] = np.where(b.pos + BLOCK <= b.think_end, "reasoning", "answer")
    r = b[b.phase == "reasoning"]

    def curve(d, min_rows=1):
        g = d.groupby("bin")
        c = pd.DataFrame({"tau": g.tau.mean(), "tconf": g.tconf.mean(), "rows": g.id.nunique(), "blocks": g.size()})
        rm = d.groupby(["bin", "id"]).tau.mean().groupby("bin")  # row-clustered standard error
        c["se"] = (rm.std() / np.sqrt(rm.size())).fillna(0)
        return c[c.rows >= min_rows].reset_index().round(4).to_dict("records")

    res = {"bin": args.bin, "rows": int(b.id.nunique()), "blocks": len(b), "curves": {}, "slopes": {}, "phase": {}}
    for sname, d in [("all", r), *r.groupby("set")]:
        res["curves"][f"{sname}/all"] = curve(d)
        for cat, dc in d.groupby("category"):
            res["curves"][f"{sname}/{cat}"] = curve(dc)
        for H in (4096, 8192, 16384):
            res["curves"][f"{sname}/fixed{H}"] = curve(d[(d.think_end >= H + BLOCK) & (d.pos < H)])
    for sname, d in [("all", b), *b.groupby("set")]:
        ph = d.groupby("phase").agg(tau=("tau", "mean"), tconf=("tconf", "mean"), blocks=("tau", "size"))
        res["phase"][sname] = ph.round(4).to_dict("index")
    sl = []
    # after the warm-up (τ rises over the first ≈ 2K tokens of every trace): slope from 2K on, rows reasoning ≥ 6K
    for (i, cat, st), d in r[(r.think_end >= 6144) & (r.pos >= 2048)].groupby(["id", "category", "set"]):
        x = d.pos.to_numpy() / 1024.0
        sl.append({"id": i, "category": cat, "set": st, "slope": float(np.polyfit(x, d.tau.to_numpy(), 1)[0]),
                   "cslope": float(np.polyfit(x, d.tconf.to_numpy(), 1)[0])})
    sl = pd.DataFrame(sl)
    rng = np.random.default_rng(0)
    for name, d in [("all", sl), *sl.groupby("set"), *sl.groupby("category")]:
        v = d.slope.to_numpy()
        boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
        res["slopes"][name] = {"rows": len(v), "tau_per_1k": round(float(v.mean()), 4),
                               "ci95": [round(float(np.quantile(boots, .025)), 4), round(float(np.quantile(boots, .975)), 4)],
                               "share_negative": round(float((v < 0).mean()), 3),
                               "tconf_per_1k": round(float(d.cslope.mean()), 5)}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=1))
    for k in ("newmix/all", "ood/all", "nemotron/all", "all/fixed8192", "all/fixed16384"):
        if k not in res["curves"]:
            continue
        print(k)
        print(pd.DataFrame(res["curves"][k]).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "run", "summarize"])
    ap.add_argument("--store-entry")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--gen")
    ap.add_argument("--group", default="newmix-test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--bin", type=int, default=1024)
    ap.add_argument("--n", type=int, default=1)
    a = ap.parse_args()
    {"check": check, "run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
