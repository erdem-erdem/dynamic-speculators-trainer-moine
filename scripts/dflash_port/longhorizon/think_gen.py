"""Thinking-mode answers from Qwen3-8B for any prompt set (2026-12-02), sharded over one vLLM server per GPU.

Sampling as the pilot (generation_config.json: T 0.6, top-p 0.95, top-k 20, min-p 0, seed 0), cap
min(32,768, 40,960 - prompt tokens). Prompts that were stored with thinking off end in the empty think block
`<think>\\n\\n</think>\\n\\n` (tokens 151667 271 151668 271); removing it gives exactly the thinking-on chat template.

    think_gen.py select-nemotron --out DIR     2,400 Nemotron train prompts (600 per category) from r0002-100k
    think_gen.py select-evals    --out DIR     NEWMIX validation + test (eval_splits.json) and OOD v4
    think_gen.py generate --out DIR --shard I --nshards 8 --endpoint URL
    think_gen.py analyze  --out DIR

prompts.parquet columns: id, group, category, prompt_token_ids, prompt_tokens, max_tokens.
"""

import argparse
import glob
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[3]
NEMO = ROOT / "datasets/eagle3-qwen3-8b-trajectories-v1/releases/r0002-100k"
NEWMIX = ROOT / "datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0001-102k"
OOD = ROOT / "output/dflash-lora/ood-v4"
SPLITS = ROOT / "examples/dflash-lora/newmix/eval_splits.json"
CONTEXT, MAX_TOKENS = 40960, 32768
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 0}
NOTHINK_SUFFIX = [151667, 271, 151668, 271]
THINK_END = 151668


def thinking_prompt(ids):
    ids = list(map(int, ids))
    assert ids[-4:] == NOTHINK_SUFFIX, ids[-8:]
    return ids[:-4]


def row(id_, group, cat, ids, **extra):
    return {"id": id_, "group": group, "category": cat, "prompt_token_ids": ids, "prompt_tokens": len(ids),
            "max_tokens": min(MAX_TOKENS, CONTEXT - len(ids)), **extra}


def save(rows, out, seed):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    random.Random(seed).shuffle(rows)  # every shard mixes all groups
    df = pd.DataFrame(rows)
    df.to_parquet(out / "prompts.parquet", index=False)
    print(df.groupby(["group", "category"]).size().to_string())


def select_nemotron(args):
    rng, rows = random.Random(20261202), []
    for cat in ("math", "code", "stem", "chat"):
        files = sorted(glob.glob(str(NEMO / cat / "*" / "train.parquet")))
        t = pd.concat([pq.read_table(f, columns=["primary_id", "input_ids", "prompt_length"]).to_pandas() for f in files])
        t = t.drop_duplicates("primary_id")
        for r in t.iloc[rng.sample(range(len(t)), 600)].itertuples(index=False):
            rows.append(row(r.primary_id, "nemotron", cat, thinking_prompt(r.input_ids[:r.prompt_length])))
    save(rows, args.out, 20261202)


def select_evals(args):
    sp = json.loads(SPLITS.read_text())
    rows = []
    for subset, s in sp["subsets"].items():
        cat = subset.rsplit("-", 1)[0]
        want = {r["primary_id"] for r in s["rows"]}
        t = pq.read_table(NEWMIX / cat / subset / "validation.parquet",
                          columns=["primary_id", "input_ids", "prompt_length"]).to_pandas()
        t = t[t.primary_id.isin(want)]
        assert len(t) == len(want), (subset, len(t), len(want))
        for r in t.itertuples(index=False):
            rows.append(row(r.primary_id, f"newmix-{s['role']}", cat, thinking_prompt(r.input_ids[:r.prompt_length]),
                            subset=subset))
    for f in sorted(OOD.glob("ood-*-00000.parquet")):
        sub = f.name.removeprefix("ood-").removesuffix("-00000.parquet")
        t = pq.read_table(f, columns=["primary_id", "input_ids", "prompt_length"]).to_pandas()
        for r in t.itertuples(index=False):
            rows.append(row(r.primary_id, "ood-v4", sub, thinking_prompt(r.input_ids[:r.prompt_length]),
                            subset=f"ood-{sub}-00000"))
    save(rows, args.out, 20261203)


def poll_metrics(base, path, stop):
    keys = ("vllm:generation_tokens_total", "vllm:num_requests_running", "vllm:num_requests_waiting",
            "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total")
    with open(path, "a") as f:
        while not stop.is_set():
            try:
                txt = requests.get(f"{base}/metrics", timeout=10).text
                rec = {"t": time.time()}
                for line in txt.splitlines():
                    for k in keys:
                        if line.startswith(k) and not line.startswith(k + "_"):
                            rec[k.split(":")[1]] = rec.get(k.split(":")[1], 0.0) + float(line.rsplit(" ", 1)[1])
                f.write(json.dumps(rec) + "\n")
                f.flush()
            except Exception:  # noqa: BLE001 -- best effort
                pass
            stop.wait(20)


def generate(args):
    out = Path(args.out)
    done = out / f"responses_shard{args.shard}.parquet"
    if done.exists():
        print(f"shard {args.shard}: already done")
        return
    prompts = pd.read_parquet(out / "prompts.parquet").to_dict("records")[args.shard::args.nshards]
    session = requests.Session()
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]
    stop = threading.Event()
    threading.Thread(target=poll_metrics, args=(args.endpoint.removesuffix("/v1"), out / f"metrics_shard{args.shard}.jsonl",
                                                stop), daemon=True).start()
    started = time.time()

    def one(rec):
        payload = {"model": model, "prompt": list(map(int, rec["prompt_token_ids"])), "max_tokens": int(rec["max_tokens"]),
                   "return_token_ids": True, "skip_special_tokens": False, **SAMPLING}
        for attempt in range(3):
            try:
                t0 = time.time()
                r = session.post(f"{args.endpoint}/completions", json=payload, timeout=4 * 3600)
                r.raise_for_status()
                (choice,) = r.json()["choices"]
                return {"id": rec["id"], "group": rec["group"], "token_ids": choice["token_ids"], "text": choice["text"],
                        "finish_reason": choice["finish_reason"], "t_start": t0 - started, "t_end": time.time() - started}
            except Exception:  # noqa: BLE001 -- retried, then raised
                if attempt == 2:
                    raise
                time.sleep(5)

    res = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, x in enumerate(pool.map(one, prompts), 1):
            res.append(x)
            if i % 50 == 0:
                print(f"shard {args.shard}: {i}/{len(prompts)} {time.time() - started:.0f}s", flush=True)
    stop.set()
    pd.DataFrame(res).to_parquet(done, index=False)
    (out / f"responses_shard{args.shard}.json").write_text(json.dumps(
        {"shard": args.shard, "params": SAMPLING, "model": model, "seconds": round(time.time() - started), "rows": len(res)},
        indent=1))


def tail_period(t, window=512, max_period=256, match=0.95):
    n = len(t)
    if n < window + max_period:
        return None
    for p in range(1, max_period + 1):
        if sum(t[i] == t[i - p] for i in range(n - window, n)) >= match * window:
            return p
    return None


def analyze(args):
    out = Path(args.out)
    prompts = pd.read_parquet(out / "prompts.parquet").drop(columns=["prompt_token_ids"])
    r = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("responses_shard*.parquet"))], ignore_index=True)
    r = r.drop(columns=["group"]).merge(prompts, on="id", validate="one_to_one")
    toks = r.token_ids.map(list)
    r["tokens"] = toks.map(len)
    r["think_tokens"] = toks.map(lambda t: t.index(THINK_END) + 1 if THINK_END in t else len(t))
    r["closed_think"] = toks.map(lambda t: THINK_END in t)
    r["answer_tokens"] = r.tokens - r.think_tokens
    r["cap"] = r.finish_reason == "length"
    r["loop"] = r.cap & toks.map(tail_period).notna()
    r.drop(columns=["token_ids", "text"]).to_parquet(out / "lengths.parquet", index=False)
    q = lambda s: {k: float(s.quantile(v)) for k, v in (("p10", .1), ("p50", .5), ("p90", .9), ("p99", .99))} | {"mean": float(s.mean())}
    summ = {}
    for (g, c), d in [*(((g, "all"), d) for g, d in r.groupby("group")), *r.groupby(["group", "category"])]:
        summ.setdefault(g, {})[c] = q(d.tokens) | {"n": len(d), "cap_rate": float(d.cap.mean()), "loop_rate": float(d.loop.mean()),
                                                    "think_p50": float(d.think_tokens.median()),
                                                    "answer_p50": float(d.answer_tokens.median())}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for g, v in summ.items():
        print(g, pd.DataFrame(v).T[["n", "p50", "p90", "mean", "cap_rate", "loop_rate"]].round(3).to_string(), sep="\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select-nemotron", "select-evals", "generate", "analyze"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=160)
    a = ap.parse_args()
    {"select-nemotron": select_nemotron, "select-evals": select_evals, "generate": generate, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
