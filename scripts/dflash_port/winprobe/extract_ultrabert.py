"""WINPROBE stage 2 (2026-12-03): UltraBERT window features, two input modes.

    CUDA_VISIBLE_DEVICES=6 python extract_ultrabert.py --model 150m --mode win

Text: the probe row's prompt + answer Qwen ids rebuilt to text from per-token bytes (common.text_with_offsets;
equal to tokenizer.decode on all 800 probe rows, prepare.json). A window [s, e) in answer tokens is the character
span [off[p+s], off[p+e]).

- win: the window's text alone (UltraBERT prepends <|endoftext|>); mean over non-special tokens.
- ctx: the whole text, left-truncated to 32,768 UltraBERT tokens (<|endoftext|> kept); a window is the mean over
  the UltraBERT tokens whose character span lies inside the window's span. coverage = covered chars / span chars;
  windows reaching into the truncated part are flagged `trunc`.

Layers: hidden states 12, 18, 24 (index 0 = embeddings). Writes feats/u{model}-{mode}.npz:
ids [n], keys [K], layers [3], x [n, K, 3, H] float32 (NaN where a window does not exist), coverage [n, K],
trunc [n, K], ntok [n, K].
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

import common as C

LAYERS = (12, 18, 24)
MAXLEN = 32768


def load(model_name):
    path = C.ROOT / f"models/ultrabert-{model_name}"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    mlm = AutoModelForMaskedLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                               trust_remote_code=True)
    return tok, mlm.base_model.cuda().eval()


@torch.no_grad()
def hidden(model, input_ids):
    out = model(input_ids=torch.tensor([input_ids], device="cuda"), output_hidden_states=True)
    return torch.stack([out.hidden_states[i][0] for i in LAYERS], 1)  # [T, 3, H]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["150m", "380m"], required=True)
    ap.add_argument("--mode", choices=["win", "ctx"], required=True)
    args = ap.parse_args()
    out = C.OUT / "feats" / f"u{args.model}-{args.mode}.npz"
    if out.exists():
        print("done already")
        return
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    rows = rows[rows.split == "probe"].sort_values("id").reset_index(drop=True)
    win = pd.read_parquet(C.OUT / "windows.parquet")
    keys = C.window_keys()
    qtok = AutoTokenizer.from_pretrained(C.TARGET)
    tb = C.byte_level_decoder(qtok)
    utok, model = load(args.model)
    H = model.config.hidden_size
    x = np.full((len(rows), len(keys), len(LAYERS), H), np.nan, np.float32)
    coverage = np.full((len(rows), len(keys)), np.nan, np.float32)
    trunc = np.zeros((len(rows), len(keys)), bool)
    ntok = np.zeros((len(rows), len(keys)), np.int32)
    t0 = time.time()
    for n, r in enumerate(rows.itertuples(index=False)):
        ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
        text, off = C.text_with_offsets(ids, tb)
        p = r.prompt_tokens
        w = win[win.id == r.id].set_index("key")
        present = [k for k in keys if k in w.index]
        spans = {k: (int(off[p + int(w.loc[k, "start"])]), int(off[p + int(w.loc[k, "end"])])) for k in present}
        if args.mode == "ctx":
            enc = utok(text, add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True)
            uid = np.asarray(enc["input_ids"])
            uoff = np.asarray(enc["offset_mapping"])
            usp = np.asarray(enc["special_tokens_mask"])
            cut_char = 0
            if len(uid) > MAXLEN:
                keep = np.r_[0, np.arange(len(uid) - (MAXLEN - 1), len(uid))]
                uid, uoff, usp = uid[keep], uoff[keep], usp[keep]
                cut_char = int(uoff[1, 0])
            hs = hidden(model, uid.tolist())
            for k in present:
                cs, ce = spans[k]
                idx = C.tokens_in_span(uoff, cs, ce, usp)
                j = keys.index(k)
                trunc[n, j] = cs < cut_char
                ntok[n, j] = len(idx)
                if len(idx) == 0:
                    continue
                x[n, j] = hs[idx].float().mean(0).cpu().numpy()
                coverage[n, j] = float((uoff[idx, 1] - uoff[idx, 0]).sum()) / max(1, ce - cs)
        else:
            for k in present:
                cs, ce = spans[k]
                enc = utok(text[cs:ce], add_special_tokens=True, return_special_tokens_mask=True)
                uid = np.asarray(enc["input_ids"])
                content = np.flatnonzero(np.asarray(enc["special_tokens_mask"]) == 0)
                j = keys.index(k)
                ntok[n, j] = len(content)
                if len(content) == 0:
                    continue
                if len(uid) > MAXLEN:
                    raise RuntimeError(f"{r.id} {k}: window of {len(uid)} encoder tokens")
                hs = hidden(model, uid.tolist())
                x[n, j] = hs[content].float().mean(0).cpu().numpy()
                coverage[n, j] = 1.0
        if (n + 1) % 50 == 0:
            print(f"u{args.model}-{args.mode}: {n + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    if np.isinf(x).any():
        raise RuntimeError("infinite features")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=rows.id.to_numpy(), keys=np.array(keys), layers=np.array(LAYERS), x=x, coverage=coverage,
             trunc=trunc, ntok=ntok)
    ok = ~np.isnan(coverage)
    print(f"u{args.model}-{args.mode}: done {len(rows)} rows {time.time() - t0:.0f}s; windows {ok.sum()}, "
          f"coverage mean {np.nanmean(coverage):.4f} min {np.nanmin(coverage):.4f} share<0.98 "
          f"{(coverage[ok] < 0.98).mean():.4f}; truncated {trunc.sum()}")


if __name__ == "__main__":
    main()
