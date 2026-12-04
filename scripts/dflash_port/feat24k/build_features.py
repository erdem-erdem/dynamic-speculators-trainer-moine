"""LHTRAIN Track B (2026-12-04): generator-input features for the NEWMIX 24K comparison.

    build_features.py tmean       # target mean pool: layers 2..34 averaged over ALL prompt tokens (20,480 dims)
    build_features.py ultrabert   # UltraBERT-150M on the prompt text, mean over non-special tokens,
                                  # hidden layers 12/18/24 concatenated (2,304 dims); needs a GPU

Rows: every row of subsets 00000..00007 (train + validation splits) of the 6 NEWMIX categories in release
n0001-102k, plus the OOD v4 rows. This covers the 24K recipe's train pool, its stored eval rows
(eval_splits.json) and OOD v4. Rows whose states are not in the newmix24k store are skipped (tmean only).
Features are keyed by the prompt token ids (`summary_features.prompt_key`), so training, validation, test and OOD
read the same vector for the same prompt, and a missing prompt fails training loudly.

tmean is the same quantity as `data.prompt_summary`'s raw mean (fp32 mean of the bf16 states). B0 (the existing
generator) uses the last prompt token of the same layers. UltraBERT follows WINPROBE's `extract_ultrabert.py`
(win mode): text = the Qwen prompt tokens decoded verbatim (chat-template markers included), UltraBERT adds its
own special tokens, and the mean runs over non-special tokens. No normalisation, as for B0's raw states.
"""

import argparse
import glob
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from speculators.bank.artifacts import digest  # noqa: E402
from speculators.generator.summary_features import prompt_key, write_features  # noqa: E402

RELEASE = ROOT / "datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0001-102k"
CATEGORIES = ("math", "code", "science", "chat", "roleplay", "formal")
SUBSETS = range(8)
OOD = ROOT / "output/dflash-lora/ood-v4"
STORE = ROOT / "output/dflash-lora/activation-store-newmix24k"
OUT = ROOT / "output/dflash-lora/feat24k/features"
UB_LAYERS = (12, 18, 24)


def rows():
    """(prompt tokens, full tokens) per row, in a fixed order."""
    out = []
    for cat in CATEGORIES:
        for k in SUBSETS:
            for split in ("train", "validation"):
                f = RELEASE / cat / f"{cat}-{k:05d}" / f"{split}.parquet"
                t = pq.read_table(f, columns=["input_ids", "prompt_length"]).to_pydict()
                out += [(ids[:n], ids) for ids, n in zip(t["input_ids"], t["prompt_length"], strict=True)]
    for f in sorted(glob.glob(str(OOD / "ood-*-00000.parquet"))):
        t = pq.read_table(f, columns=["input_ids", "prompt_length"]).to_pydict()
        out += [(ids[:n], ids) for ids, n in zip(t["input_ids"], t["prompt_length"], strict=True)]
    return out


def store_path(identity, tokens):
    key = digest({**identity, "kind": "full", "tokens": [int(t) for t in tokens]})
    return STORE / key[:2] / f"{key}.safetensors"


def tmean():
    identity = json.loads((STORE / "identity.json").read_text())
    todo = {}
    for prompt, full in rows():
        todo.setdefault(prompt_key(prompt), (prompt, full))  # one vector per distinct prompt
    print(f"{len(todo)} distinct prompts", flush=True)

    def one(item):
        key, (prompt, full) = item
        path = store_path(identity, full)
        if not path.is_file():
            return key, None
        with safe_open(str(path), "pt") as f:
            ids = f.get_slice("token_ids")[: len(prompt)]
            if ids.tolist() != [int(t) for t in prompt]:
                raise ValueError(f"{path}: stored tokens differ from the prompt")
            states = f.get_slice("hidden_states")[: len(prompt)]  # [P, 6, 4096] bf16, reads only the prompt
        return key, states[:, :-1].flatten(1).float().mean(0)

    keys, values, missing, t0 = [], [], 0, time.time()
    with ThreadPoolExecutor(32) as pool:
        for n, (key, value) in enumerate(pool.map(one, todo.items()), 1):
            if value is None:
                missing += 1
            else:
                keys.append(key)
                values.append(value)
            if n % 5000 == 0:
                print(f"tmean {n}/{len(todo)} missing {missing} {time.time() - t0:.0f}s", flush=True)
    write_features(OUT / "tmean.safetensors", keys, torch.stack(values), name="tmean",
                   description="Qwen3-8B layers 2/10/18/26/34, fp32 mean over all prompt tokens (newmix24k store)")
    print(f"tmean: {len(keys)} prompts, {missing} not in the store, {time.time() - t0:.0f}s", flush=True)


def ultrabert():
    from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: PLC0415

    qtok = AutoTokenizer.from_pretrained(ROOT / "models/qwen3-8b")
    path = ROOT / "models/ultrabert-150m"
    utok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 trust_remote_code=True).base_model.cuda().eval()
    todo = {}
    for prompt, _ in rows():
        todo.setdefault(prompt_key(prompt), prompt)
    print(f"{len(todo)} distinct prompts", flush=True)
    keys, values, t0 = [], [], time.time()
    with torch.no_grad():
        for n, (key, prompt) in enumerate(todo.items(), 1):
            text = qtok.decode(prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            enc = utok(text, add_special_tokens=True, return_special_tokens_mask=True)
            content = np.flatnonzero(np.asarray(enc["special_tokens_mask"]) == 0)
            if len(content) == 0:
                raise ValueError("prompt without content tokens")
            out = model(input_ids=torch.tensor([enc["input_ids"]], device="cuda"), output_hidden_states=True)
            hs = torch.stack([out.hidden_states[i][0] for i in UB_LAYERS], 1)  # [T, 3, 768]
            keys.append(key)
            values.append(hs[torch.as_tensor(content, device="cuda")].float().mean(0).flatten().cpu())
            if n % 5000 == 0:
                print(f"ultrabert {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    write_features(OUT / "ultrabert150m.safetensors", keys, torch.stack(values), name="ultrabert150m",
                   description="UltraBERT-150M on the decoded prompt text, mean over non-special tokens, "
                               "hidden layers 12/18/24 concatenated")
    print(f"ultrabert: {len(keys)} prompts, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["tmean", "ultrabert"])
    {"tmean": tmean, "ultrabert": ultrabert}[ap.parse_args().kind]()
