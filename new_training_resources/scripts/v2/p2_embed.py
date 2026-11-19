"""v2 P2: Qwen3-Embedding-0.6B embeddings of every pool prompt, on GPU 0 only.

Text embedded: `_dedup_text` (the meaningful content, without SQL / Lean / TikZ templates; for role-play the user
question). Extra sets: role-play character profiles (one per character_id) and the OOD benchmark prompts.
No instruction prefix (symmetric similarity), max 512 tokens, last-token pooling, L2-normalised, float16, 1024 dims.

Writes data/processed/v2/emb/{domain}/{sub}.npy (row order = pool file order) + {sub}.ids.parquet;
extras in emb/_extra/{persona_profiles,bench}.npy + .ids.parquet. Resumable per file.

Usage: CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p2_embed.py [--test 1000] [--only coding/kodcode] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from common import load_config, p, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
OUT = PROC / "v2" / "emb"
MODEL = "Qwen/Qwen3-Embedding-0.6B"
MAX_LEN = 512
TOK_BUDGET = 512 * 512  # padded tokens per batch


class Embedder:
    def __init__(self):
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "run with CUDA_VISIBLE_DEVICES=0 (GPU 1 is not ours)"
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=True)["input_ids"]
        lens = np.array([len(x) for x in enc])
        order = np.argsort(-lens)
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        pad = self.tok.pad_token_id
        i = 0
        while i < len(order):
            L = int(lens[order[i]])
            bs = max(1, min(1024, TOK_BUDGET // max(L, 1)))
            idx = order[i:i + bs]
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for j, k in enumerate(idx):
                s = enc[k]
                ids[j, L - len(s):] = torch.tensor(s)
                att[j, L - len(s):] = 1
            h = self.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, -1]
            out[idx] = F.normalize(h.float(), dim=-1).cpu().numpy().astype(np.float16)
            i += len(idx)
        return out


def save(path: Path, ids: pd.DataFrame, emb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy.tmp.npy"), emb)
    ids.to_parquet(path.with_suffix(".ids.parquet"), index=False)
    os.replace(path.with_suffix(".npy.tmp.npy"), path.with_suffix(".npy"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int)
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    emb = Embedder()
    stats = {}
    files = sorted((PROC / "pool").glob("*/*.parquet"))
    if a.only:
        files = [f for f in files if f"{f.parent.name}/{f.stem}" == a.only]
    files.sort(key=lambda f: f.stat().st_size)
    for f in files:
        key = f"{f.parent.name}/{f.stem}"
        out = OUT / f.parent.name / f"{f.stem}.npy"
        if out.exists() and not a.force and not a.test:
            print(f"{key}: exists, skipped")
            continue
        d = pd.read_parquet(f, columns=["id", "_dedup_text"])
        if a.test:
            d = d.head(a.test)
        t0 = time.time()
        e = emb(d._dedup_text.fillna("").tolist())
        secs = time.time() - t0
        stats[key] = {"rows": len(d), "secs": round(secs, 1), "rows_per_s": round(len(d) / max(secs, 1e-6))}
        print(f"{key}: {len(d):,} rows in {secs:.0f}s ({len(d) / max(secs, 1e-6):,.0f}/s)", flush=True)
        if a.test:
            # sanity: self-similarity of a reworded copy and of a random pair
            t = d._dedup_text.iloc[0]
            v = emb([t, t.replace(".", " .").lower(), d._dedup_text.iloc[-1]])
            print(f"   sanity cos(text, lowercased copy)={float(v[0] @ v[1]):.3f} cos(text, other)={float(v[0] @ v[2]):.3f}")
            continue
        save(out, d[["id"]], e)

    extra = OUT / "_extra"
    if not a.only:
        # role-play character profiles, one per character
        if a.force or a.test or not (extra / "persona_profiles.npy").exists():
            d = pd.read_parquet(PROC / "pool" / "persona_roleplay" / "opencharacter.parquet",
                                columns=["persona_profile", "meta"])
            d["character_id"] = d.meta.map(lambda m: str(json.loads(m).get("character_id")))
            u = d.drop_duplicates("character_id")[["character_id", "persona_profile"]]
            if a.test:
                u = u.head(a.test)
            t0 = time.time()
            e = emb(u.persona_profile.fillna("").tolist())
            print(f"persona_profiles: {len(u):,} in {time.time() - t0:.0f}s")
            if not a.test:
                save(extra / "persona_profiles.npy", u[["character_id"]], e)
        if a.force or a.test or not (extra / "bench.npy").exists():
            from bench import load_bench
            b = load_bench()
            e = emb(b.text.tolist())
            print(f"bench: {len(b):,}")
            if not a.test:
                save(extra / "bench.npy", b[["bench", "bench_id"]], e)
    if not a.test and stats:
        old = {}
        sp = PROC / "v2" / "p2_stats.json"
        if sp.exists():
            old = json.loads(sp.read_text())
        old.update(stats)
        write_json(sp, old)


if __name__ == "__main__":
    main()
