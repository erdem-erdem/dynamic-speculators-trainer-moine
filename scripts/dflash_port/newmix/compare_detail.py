"""NEWMIX: detailed stored-vs-fresh comparison for a filled store (run by compare_detail.sh, extractor running).

The fill's 32-row check reported full hidden states max |diff| 26.0 (earlier stores: 0.0). This measures, for the
first N rows the check used (and N later rows):
- per hidden-state layer: max |diff|, max |stored|, relative max |diff| / max |stored|, mean |diff| / mean |stored|,
  share of differing elements, max diff in bf16 ulps of the stored value;
- determinism: the same row extracted twice alone (sequential) -> identical?
- batching: the rows extracted concurrently (like the fill) vs alone.
Writes <store>/fills/compare_detail-<time>.json and prints a summary.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fill_activation_store as fas  # noqa: E402
import run_arm  # noqa: E402

from speculators.generator.activation_store import check_extraction_provenance  # noqa: E402
from speculators.generator.local_campaign import load_local_inputs  # noqa: E402
from speculators.generator.online_activations import OnlineActivations  # noqa: E402


def stats(old, new):
    o, n = old.float(), new.float()
    d = (o - n).abs()
    # bf16 ulp of the stored value: 2^(exponent - 7)
    ulp = torch.ldexp(torch.ones_like(o), torch.frexp(o.abs().clamp_min(1e-30))[1] - 8)
    return {"max_abs": float(d.max()), "max_stored": float(o.abs().max()),
            "rel_max": float(d.max() / o.abs().max().clamp_min(1e-30)),
            "rel_mean": float(d.mean() / o.abs().mean().clamp_min(1e-30)),
            "frac_diff": float((d > 0).float().mean()), "max_ulps": float((d / ulp).max())}


def layer_stats(old, new, layers):
    """old/new: stored hidden states [tokens, layers, hidden]; split per layer."""
    if old.dim() != 3 or old.shape[1] != len(layers):
        raise ValueError(f"unexpected hidden-state shape {tuple(old.shape)}")
    parts = zip(old.unbind(1), new.unbind(1), strict=True)
    return {str(layer): stats(a, b) for layer, (a, b) in zip(layers, parts, strict=True)}


def fresh(cache, index):
    """Extraction through vLLM; the caller has switched the store off (cache.store is None)."""
    assert cache.store is None
    return cache._generate(index, False)  # noqa: SLF001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe", type=Path)
    ap.add_argument("--rows", type=int, default=16)
    args = ap.parse_args()
    res = run_arm.resolve(args.recipe.resolve(), tier="store-fill", output_root=Path("output/dflash-lora/store-fill"),
                          wandb=False, store_mode="write", hub=False, materialize=True)
    cfg = res.cfg
    job = run_arm.training_job(cfg)
    inputs = load_local_inputs(cfg)
    indices = fas.pool_indices(inputs, job)
    rows = indices[: args.rows] + indices[len(indices) // 2: len(indices) // 2 + args.rows]
    cache = OnlineActivations(cfg, inputs.rows, inputs.banks["math"])
    mine = check_extraction_provenance(Path(sys.argv[0]).resolve().parents[3] / "output/dflash-lora/newmix/compare-provenance"
                                       / Path(cfg.online.activation_store.path).name / "vllm")
    same_extractor = mine == cache.store.extractor
    layers = list(cache.bank.hidden_states.layer_ids)
    out = {"recipe": str(args.recipe), "rows": rows, "same_extractor_settings": same_extractor, "per_row": []}
    store = cache.store
    try:
        cache.check_server()
        cache.store = None  # every extraction below bypasses the store
        alone = {i: fresh(cache, i) for i in rows}            # sequential, one request at a time
        again = {i: fresh(cache, i) for i in rows[:4]}         # repeat alone: determinism
        with ThreadPoolExecutor(len(rows)) as pool:            # concurrent, like the fill
            batched = dict(zip(rows, pool.map(lambda i: fresh(cache, i), rows), strict=True))
        cache.store = store
        for i in rows:
            r = inputs.rows[i]
            stored = store.get(r["input_ids"], summary=False)
            entry = {"index": i, "seq_len": r["seq_len"], "category": r["category"]}
            for name, other in (("stored_vs_alone", alone[i]), ("stored_vs_batched", batched[i]),
                                ("alone_vs_batched", None)):
                a, b = (stored, other) if other is not None else (alone[i], batched[i])
                entry[name] = {k: (layer_stats(a[k], b[k], layers) if k == "hidden_states"
                                   else bool(torch.equal(a[k], b[k]))) for k in a}
            if i in again:
                entry["alone_repeat_identical"] = all(torch.equal(alone[i][k], again[i][k]) for k in alone[i])
            out["per_row"].append(entry)
    finally:
        cache.store = store
        cache.close()

    def agg(name):
        hs = [e[name]["hidden_states"] for e in out["per_row"]]
        return {str(layer): {"max_abs": max(h[str(layer)]["max_abs"] for h in hs),
                             "rel_max": max(h[str(layer)]["rel_max"] for h in hs),
                             "rel_mean": max(h[str(layer)]["rel_mean"] for h in hs),
                             "frac_diff": max(h[str(layer)]["frac_diff"] for h in hs),
                             "max_ulps": max(h[str(layer)]["max_ulps"] for h in hs),
                             "rows_identical": sum(h[str(layer)]["max_abs"] == 0 for h in hs)} for layer in layers}
    out["summary"] = {n: agg(n) for n in ("stored_vs_alone", "stored_vs_batched", "alone_vs_batched")}
    out["summary"]["alone_repeat_identical"] = [e.get("alone_repeat_identical") for e in out["per_row"][:4]]
    path = Path(cfg.online.activation_store.path) / "fills" / f"compare_detail-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    print("same_extractor_settings", same_extractor, "->", path)


if __name__ == "__main__":
    main()
