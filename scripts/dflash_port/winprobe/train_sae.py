"""WINPROBE stage 3 (2026-12-03): train TopK SAEs (the learned up-projection, option B) on target states.

    CUDA_VISIBLE_DEVICES=4 python train_sae.py --layer 18            # trains widths 2x and 4x together
    CUDA_VISIBLE_DEVICES=4 python train_sae.py --layer 18 --eval-only

Training tokens: answer tokens of the `train` split (no prompt shared with the probe rows), streamed from target
forwards that stop after decoder layer L, standardized per dimension (μ, σ from a pre-pass over 150 rows), shuffled
through a token buffer. Tokens whose standardized norm exceeds 20× the pre-pass median are skipped in training
(counted; kept in evaluation). Both widths see the same batches. Linear warm-up (200 steps), linear decay over the
last 20 % of steps.

Quality gate on held-out probe rows (25 per category): FVU over all answer tokens, dead latents (never active), and
the target's next-token CE on 20 probe rows (first 4,096 answer tokens) with layer L's output at answer positions
replaced by the destandardized reconstruction, against clean and mean-ablated CE.
Writes sae/L{L}_{w}x.pt, sae/L{L}_{w}x_init.pt (random-init control), sae/L{L}_train.jsonl, sae/L{L}_eval.json.

`--kind mlp` (bonus, 2026-12-03) trains the dense MLP up-projection (sae.MLPUp, width 2x) on the same stream with
the same schedule and gate; files sae/L{L}_mlp2x.pt, _init.pt, sae/L{L}_mlp_train.jsonl, sae/L{L}_mlp_eval.json.
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch

import common as C
from sae import MLPUp, Standardizer, TopKSAE

sys.path.insert(0, str(C.ROOT / "scripts/dflash_port/longhorizon"))
from drift import load_target  # noqa: E402

D = 4096


class Stop(Exception):
    pass


def build(kind, w, k, seed):
    if kind == "mlp":
        return MLPUp(D, w * D, seed=seed)
    return TopKSAE(D, w * D, k=k, seed=seed)


def stem(kind, layer):
    """Per-layer file stem: L18 (SAE) or L18_mlp (MLP)."""
    return f"L{layer}" if kind == "sae" else f"L{layer}_{kind}"


def tag(kind, layer, w):
    """Checkpoint stem: L18_2x (SAE) or L18_mlp2x (MLP)."""
    return f"L{layer}_{w}x" if kind == "sae" else f"L{layer}_{kind}{w}x"


def layer_states(model, ids, layer):
    """Output of decoder layer `layer` (store id; module layers[layer-1]) for all positions: [T, 4096] bf16."""
    got = {}

    def hook(mod, inp, out):
        got["h"] = (out[0] if isinstance(out, tuple) else out)[0]
        raise Stop

    h = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    except Stop:
        pass
    finally:
        h.remove()
    return got["h"]


def answer_states(model, r, layer):
    ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
    return layer_states(model, ids, layer)[r.prompt_tokens:]


def fit_standardizer(model, rows, layer, n_rows=150):
    s = torch.zeros(D, dtype=torch.float64, device="cuda")
    s2 = torch.zeros(D, dtype=torch.float64, device="cuda")
    n = 0
    for r in rows.iloc[:n_rows].itertuples(index=False):
        h = answer_states(model, r, layer).double()
        s += h.sum(0)
        s2 += (h * h).sum(0)
        n += h.shape[0]
    mu = s / n
    sd = (s2 / n - mu * mu).clamp_min(1e-12).sqrt()
    std = Standardizer(D).cuda()
    std.mu.copy_(mu.float())
    std.sd.copy_(sd.float())
    norms = []
    for r in rows.iloc[:20].itertuples(index=False):
        norms.append(std(answer_states(model, r, layer)).norm(dim=-1).cpu())
    return std, float(torch.cat(norms).median()), n


def train(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    out = C.OUT / args.outdir
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    rows = rows[rows.split == "train"].sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)
    if args.smoke:
        rows = rows.iloc[:8]
    model = load_target("cuda")
    std, med, n_std = fit_standardizer(model, rows, args.layer, n_rows=150 if not args.smoke else 4)
    thr = 20.0 * med
    saes = {w: build(args.kind, w, args.k, C.SEED + w).cuda() for w in args.widths}
    cfg = lambda w: {"d": D, "m": w * D, "k": args.k, "kind": args.kind}  # noqa: E731
    for w, s in saes.items():
        torch.save({"state": s.state_dict(), "std": std.state_dict(), "cfg": cfg(w), "layer": args.layer},
                   out / f"{tag(args.kind, args.layer, w)}_init.pt")
    opts = {w: torch.optim.Adam(s.parameters(), lr=args.lr) for w, s in saes.items()}
    total_tokens = int(rows.token_ids.map(len).sum()) * args.epochs
    total_steps = max(1, total_tokens // args.bs)
    log = open(out / f"{stem(args.kind, args.layer)}_train.jsonl", "w")
    log.write(json.dumps({"std_rows": 150, "std_tokens": n_std, "median_norm": med, "outlier_thr": thr,
                          "total_tokens_est": total_tokens, "total_steps_est": total_steps}) + "\n")
    step, seen, skipped, t0 = 0, 0, 0, time.time()
    ema = {w: None for w in saes}
    buf = []

    def lr_at(st):
        warm = min(1.0, (st + 1) / 200)
        decay_start = int(0.8 * total_steps)
        dec = 1.0 if st < decay_start else max(0.0, (total_steps - st) / max(1, total_steps - decay_start))
        return args.lr * warm * dec

    def run_batches(X, final=False):
        nonlocal step, seen
        X = X[torch.randperm(X.shape[0], device=X.device)]
        n_use = X.shape[0] if final else X.shape[0] - args.buffer // 2
        n_b = n_use // args.bs
        for b in range(n_b):
            xb = X[b * args.bs:(b + 1) * args.bs]
            for w, s in saes.items():
                for g in opts[w].param_groups:
                    g["lr"] = lr_at(step)
                loss, st = s.loss(xb)
                opts[w].zero_grad(set_to_none=True)
                loss.backward()
                opts[w].step()
                s.normalize_decoder()
                ema[w] = st if ema[w] is None else {k: 0.98 * ema[w][k] + 0.02 * st[k] for k in st}
            step += 1
            seen += args.bs
            if step % 100 == 0:
                rec = {"step": step, "tokens": seen, "lr": lr_at(step), "skipped": skipped,
                       "tok_s": seen / (time.time() - t0),
                       **{f"{w}x_{k}": round(v, 5) for w in saes for k, v in ema[w].items()}}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
        return X[n_b * args.bs:]

    for ep in range(args.epochs):
        order = np.random.default_rng(C.SEED + ep).permutation(len(rows))
        for i, ri in enumerate(order):
            r = rows.iloc[ri]
            x = std(answer_states(model, r, args.layer))
            keep = x.norm(dim=-1) <= thr
            skipped += int((~keep).sum())
            buf.append(x[keep])
            if sum(b.shape[0] for b in buf) >= args.buffer:
                buf = [run_batches(torch.cat(buf))]
        print(f"epoch {ep} done: step {step} tokens {seen} skipped {skipped} {time.time() - t0:.0f}s", flush=True)
        for w, s in saes.items():
            torch.save({"state": s.state_dict(), "std": std.state_dict(), "cfg": cfg(w), "layer": args.layer,
                        "epoch": ep, "step": step}, out / f"{tag(args.kind, args.layer, w)}.pt")
    if buf:
        run_batches(torch.cat(buf), final=True)
    for w, s in saes.items():
        torch.save({"state": s.state_dict(), "std": std.state_dict(), "cfg": cfg(w), "layer": args.layer,
                    "epoch": args.epochs, "step": step}, out / f"{tag(args.kind, args.layer, w)}.pt")
    log.write(json.dumps({"done": True, "steps": step, "tokens": seen, "skipped": skipped,
                          "seconds": time.time() - t0}) + "\n")
    log.close()
    return model


def load_sae(path):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    s = (MLPUp(cfg["d"], cfg["m"]) if cfg.get("kind", "sae") == "mlp" else TopKSAE(cfg["d"], cfg["m"], k=cfg["k"])).cuda()
    s.load_state_dict(ck["state"])
    std = Standardizer(cfg["d"]).cuda()
    std.load_state_dict(ck["std"])
    return s.eval(), std


@torch.no_grad()
def ce_with(model, ids, p, layer, replace=None):
    """Mean next-token CE over answer positions; `replace(h)` maps layer L's output at answer positions."""
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[0, p:] = replace(h[0, p:]).to(h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    hd = model.model.layers[layer - 1].register_forward_hook(hook) if replace else None
    try:
        logits = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0].float()
    finally:
        if hd:
            hd.remove()
    tgt = torch.tensor(ids[p + 1:], device="cuda")
    return float(torch.nn.functional.cross_entropy(logits[p:-1], tgt))


@torch.no_grad()
def evaluate(args, model=None):
    torch.backends.cuda.matmul.allow_tf32 = True
    out = C.OUT / args.outdir
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    probe = rows[rows.split == "probe"]
    n_ev, n_ce = (25, 5) if not args.smoke else (1, 1)
    ev = pd.concat([g.sample(n_ev, random_state=C.SEED) for _, g in probe.groupby("category")])
    ce_rows = pd.concat([g.sample(n_ce, random_state=C.SEED + 1) for _, g in probe.groupby("category")])
    if model is None:
        model = load_target("cuda")
    res = {"layer": args.layer, "eval_rows": len(ev), "ce_rows": len(ce_rows)}
    for kind in ("", "_init"):
        for w in args.widths:
            s, std = load_sae(out / f"{tag(args.kind, args.layer, w)}{kind}.pt")
            se, tot, mu_acc, n, fired = 0.0, 0.0, torch.zeros(D, dtype=torch.float64, device="cuda"), 0, None
            # two passes would be exact; accumulate Σx, Σx², Σ‖x - x̂‖² and get the total variance from moments
            sx2 = 0.0
            for r in ev.itertuples(index=False):
                x = std(answer_states(model, r, args.layer))
                xh, z = s(x)
                se += float((x - xh).pow(2).sum())
                sx2 += float(x.double().pow(2).sum())
                mu_acc += x.double().sum(0)
                n += x.shape[0]
                f = (z > 0).any(0)
                fired = f if fired is None else fired | f
            tot = sx2 - float((mu_acc * mu_acc).sum()) / n
            key = f"{w}x{kind or '_trained'}"
            res[key] = {"fvu": se / tot, "dead_share": float((~fired).float().mean()), "tokens": n}
            ce = {"clean": [], "sae": [], "mean_abl": []}
            for r in ce_rows.itertuples(index=False):
                ids = (list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids)))[:r.prompt_tokens + 4096]
                p = r.prompt_tokens
                ce["clean"].append(ce_with(model, ids, p, args.layer))
                ce["sae"].append(ce_with(model, ids, p, args.layer, lambda h: std.inverse(s(std(h))[0])))
                ce["mean_abl"].append(ce_with(model, ids, p, args.layer, lambda h: std.mu.expand_as(h)))
            m = {k: float(np.mean(v)) for k, v in ce.items()}
            m["recovered"] = (m["mean_abl"] - m["sae"]) / (m["mean_abl"] - m["clean"])
            res[key]["ce"] = m
            res[key]["gate_pass"] = bool(res[key]["fvu"] < 0.35 and m["recovered"] >= 0.5)
            print(key, json.dumps(res[key]), flush=True)
    res["kind"] = args.kind
    (out / f"{stem(args.kind, args.layer)}_eval.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--kind", choices=["sae", "mlp"], default="sae", help="sae: TopK SAE; mlp: dense MLP up-projection")
    ap.add_argument("--widths", type=lambda s: [int(v) for v in s.split(",")], default=None,
                    help="default: 2,4 for sae; 2 for mlp")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--buffer", type=int, default=262144)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="8 train rows, small buffer, tiny eval, into sae_smoke/")
    args = ap.parse_args()
    args.outdir = "sae_smoke" if args.smoke else "sae"
    if args.widths is None:
        args.widths = [2, 4] if args.kind == "sae" else [2]
    if args.smoke:
        args.buffer, args.bs, args.epochs = 32768, 2048, 1
    model = None if args.eval_only else train(args)
    evaluate(args, model)


if __name__ == "__main__":
    main()
