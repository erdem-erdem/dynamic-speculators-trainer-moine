"""Long-horizon pilot (2026-12-02): how long are Qwen3-8B thinking-mode answers, and how fast can 8 H100s make them?

2,400 train prompts of the v4 pool (400 per domain, round-robin over sub-domains, seeded), chat template with
thinking ON, the model's recommended thinking sampling (generation_config.json: T 0.6, top-p 0.95, top-k 20,
min-p 0), cap min(32,768, 40,960 - prompt tokens). Sharded over 8 servers (one per GPU), each shard mixes all domains.

    think_pilot.py select   --out DIR
    think_pilot.py generate --out DIR --shard I --nshards 8 --endpoint http://127.0.0.1:PORT/v1
    think_pilot.py analyze  --out DIR
"""

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "new_training_resources/data/final/v4_refined_pool/train.parquet"
TOKENIZER = ROOT / "models/qwen3-8b"
DOMAINS = {"math": "math", "coding": "code", "science": "science",
           "general_chat": "chat", "persona_roleplay": "roleplay", "formal_structured": "formal"}
PER_DOMAIN = 400
SEED = 20261202
CONTEXT = 40960
MAX_TOKENS = 32768
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 0}
THINK_END = 151668  # </think>


def select(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    train = pd.read_parquet(POOL, columns=["id", "domain", "sub_domain", "messages", "task_type"])
    rng = random.Random(SEED)
    picks = []
    for dom in DOMAINS:
        d = train[train.domain == dom]
        queues = {s: rng.sample(sorted(g.id), min(len(g), PER_DOMAIN)) for s, g in d.groupby("sub_domain")}
        order, k = sorted(queues), 0
        chosen = []
        while len(chosen) < PER_DOMAIN:
            q = queues[order[k % len(order)]]
            if q:
                chosen.append(q.pop())
            k += 1
        picks += chosen
    rng.shuffle(picks)  # every shard mixes all domains
    sel = train.set_index("id").loc[picks].reset_index()
    rows = []
    for row in sel.itertuples(index=False):
        msgs = [{"role": m["role"], "content": m["content"]} for m in row.messages]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok.encode(text, add_special_tokens=False)
        rows.append({"id": row.id, "domain": row.domain, "category": DOMAINS[row.domain], "sub_domain": row.sub_domain,
                     "task_type": row.task_type, "prompt_token_ids": ids, "prompt_tokens": len(ids),
                     "max_tokens": min(MAX_TOKENS, CONTEXT - len(ids))})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "prompts.parquet", index=False)
    print(df.groupby(["category", "sub_domain"]).size().to_string())


def poll_metrics(base, path, stop):
    """vLLM /metrics every 20 s: cumulative generated tokens, running / waiting requests, KV usage."""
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
    prompts = pd.read_parquet(out / "prompts.parquet").to_dict("records")[args.shard::args.nshards]
    session = requests.Session()
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]
    stop = threading.Event()
    th = threading.Thread(target=poll_metrics, args=(args.endpoint.removesuffix("/v1"),
                                                     out / f"metrics_shard{args.shard}.jsonl", stop), daemon=True)
    th.start()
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
                ids = choice["token_ids"]
                return {"id": rec["id"], "token_ids": ids, "text": choice["text"], "finish_reason": choice["finish_reason"],
                        "t_start": t0 - started, "t_end": time.time() - started}
            except Exception:  # noqa: BLE001 -- retried, then raised
                if attempt == 2:
                    raise
                time.sleep(5)

    res = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, x in enumerate(pool.map(one, prompts), 1):
            res.append(x)
            if i % 25 == 0:
                print(f"shard {args.shard}: {i}/{len(prompts)} {time.time() - started:.0f}s", flush=True)
    stop.set()
    pd.DataFrame(res).to_parquet(out / f"responses_shard{args.shard}.parquet", index=False)
    (out / f"responses_shard{args.shard}.json").write_text(json.dumps(
        {"shard": args.shard, "params": SAMPLING, "model": model, "seconds": round(time.time() - started),
         "rows": len(res)}, indent=1))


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
    r = r.merge(prompts, on="id", validate="one_to_one")
    toks = r.token_ids.map(list)
    r["tokens"] = toks.map(len)
    r["think_tokens"] = toks.map(lambda t: t.index(THINK_END) + 1 if THINK_END in t else len(t))
    r["closed_think"] = toks.map(lambda t: THINK_END in t)
    r["answer_tokens"] = r.tokens - r.think_tokens
    r["cap"] = r.finish_reason == "length"
    r["loop"] = r.cap & toks.map(tail_period).notna()
    r.drop(columns=["token_ids", "text"]).to_parquet(out / "lengths.parquet", index=False)
    # throughput: per shard generated tokens over wall time, and the saturated rate (while requests were waiting)
    tp = []
    for p in sorted(out.glob("metrics_shard*.jsonl")):
        m = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines()]).dropna(subset=["generation_tokens_total"])
        sat = m[m.get("num_requests_waiting", 0) > 0]
        rate = lambda d: (d.generation_tokens_total.iloc[-1] - d.generation_tokens_total.iloc[0]) / (d.t.iloc[-1] - d.t.iloc[0]) if len(d) > 2 else None
        tp.append({"shard": p.stem, "mean_rate": rate(m), "saturated_rate": rate(sat),
                   "peak_running": float(m.num_requests_running.max()), "wall_s": float(m.t.iloc[-1] - m.t.iloc[0])})
    q = lambda s: {k: float(s.quantile(v)) for k, v in (("p10", .1), ("p50", .5), ("p90", .9), ("p99", .99))} | {"mean": float(s.mean())}
    summ = {"n": len(r), "all": q(r.tokens), "think": q(r.think_tokens), "answer": q(r.answer_tokens),
            "cap_rate": float(r.cap.mean()), "loop_rate": float(r.loop.mean()), "closed_think_rate": float(r.closed_think.mean()),
            "by_category": {c: q(g.tokens) | {"cap_rate": float(g.cap.mean()), "loop_rate": float(g.loop.mean())}
                            for c, g in r.groupby("category")},
            "throughput": tp}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "throughput"}, indent=1))
    print(pd.DataFrame(tp).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "generate", "analyze"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=300)
    a = ap.parse_args()
    {"select": select, "generate": generate, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
