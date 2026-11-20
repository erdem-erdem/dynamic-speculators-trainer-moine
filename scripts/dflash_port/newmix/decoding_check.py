"""NEWMIX decoding check (user 2026-11-20): does Qwen3-8B loop under greedy decoding?

1,000 prompts from the NEWMIX store candidate pool (per domain the first 17,000 train rows by the dataset's
`sample_order`; formal split equally over SQL / Lean / TikZ), ~167 per domain, seeded. Each prompt is answered
twice by the target served with `launch_vllm.py responses`: greedy (temperature 0) and the r0001 sampling
(T 0.7, top-p 0.8, top-k 20, seed 0). Thinking off, response cap min(4096, 8192 - prompt tokens), as the stores.

    decoding_check.py select  --out DIR
    decoding_check.py generate --out DIR --mode greedy|sample --endpoint http://127.0.0.1:8000/v1
    decoding_check.py analyze --out DIR

Loop metrics per response (token level):
- `cap`: finish_reason == "length" (hit the token cap);
- `tail_period`: smallest period p <= 256 such that >= 95 % of the last 512 tokens equal the token p earlier
  (a verbatim cycle at the end), None otherwise; needs >= 768 tokens;
- `distinct4`: unique 4-grams / 4-grams;
- `loop` = cap and tail_period is not None (the response ran into a verbatim cycle until the cap).
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "new_training_resources/data/final/v4_refined_pool/train.parquet"
TOKENIZER = ROOT / "models/qwen3-8b"
DOMAINS = {  # dataset domain -> store category
    "math": "math", "coding": "code", "science": "science",
    "general_chat": "chat", "persona_roleplay": "roleplay", "formal_structured": "formal",
}
PER_DOMAIN_POOL = 17_000
N_PROMPTS = 1_000
SEED = 20261120
CONTEXT = 8192
MAX_TOKENS = 4096
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0}
GREEDY = {"temperature": 0.0, "seed": 0}


def candidate_pool(train):
    """Per domain the first PER_DOMAIN_POOL rows by sample_order (formal: equal thirds of sql / lean / tikz)."""
    out = []
    for dom in DOMAINS:
        d = train[train.domain == dom].sort_values("sample_order")
        if dom == "formal_structured":
            subs = sorted(d.sub_domain.unique())
            k, r = divmod(PER_DOMAIN_POOL, len(subs))
            parts = [d[d.sub_domain == s].head(k + (i < r)) for i, s in enumerate(subs)]
            d = pd.concat(parts)
        else:
            d = d.head(PER_DOMAIN_POOL)
        assert len(d) == PER_DOMAIN_POOL, (dom, len(d))
        out.append(d)
    return pd.concat(out, ignore_index=True)


def select(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    train = pd.read_parquet(POOL, columns=["id", "domain", "sub_domain", "messages", "sample_order", "task_type"])
    pool = candidate_pool(train)
    rng = random.Random(SEED)
    k, r = divmod(N_PROMPTS, len(DOMAINS))
    picks = []
    for i, dom in enumerate(DOMAINS):
        ids = sorted(pool[pool.domain == dom].id)
        picks += rng.sample(ids, k + (i < r))
    sel = pool.set_index("id").loc[picks].reset_index()
    rows = []
    for row in sel.itertuples(index=False):
        msgs = [{"role": m["role"], "content": m["content"]} for m in row.messages]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        rows.append({"id": row.id, "domain": row.domain, "category": DOMAINS[row.domain], "sub_domain": row.sub_domain,
                     "task_type": row.task_type, "prompt_token_ids": ids,
                     "max_tokens": min(MAX_TOKENS, CONTEXT - len(ids))})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "prompts.parquet", index=False)
    print(pd.DataFrame(rows).groupby(["category", "sub_domain"]).size().to_string())


def generate(args):
    out = Path(args.out)
    prompts = pd.read_parquet(out / "prompts.parquet").to_dict("records")
    params = GREEDY if args.mode == "greedy" else SAMPLING
    session = requests.Session()
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]

    def one(rec):
        payload = {"model": model, "prompt": list(map(int, rec["prompt_token_ids"])), "max_tokens": int(rec["max_tokens"]),
                   "return_token_ids": True, **params}
        for attempt in range(3):
            try:
                r = session.post(f"{args.endpoint}/completions", json=payload, timeout=3600)
                r.raise_for_status()
                (choice,) = r.json()["choices"]
                return {"id": rec["id"], "token_ids": choice["token_ids"], "text": choice["text"],
                        "finish_reason": choice["finish_reason"]}
            except Exception:  # noqa: BLE001 -- retried, then raised
                if attempt == 2:
                    raise
                time.sleep(5)

    started, res = time.time(), []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, x in enumerate(pool.map(one, prompts), 1):
            res.append(x)
            if i % 100 == 0:
                print(f"{args.mode}: {i}/{len(prompts)} {time.time() - started:.0f}s", flush=True)
    pd.DataFrame(res).to_parquet(out / f"responses_{args.mode}.parquet", index=False)
    (out / f"responses_{args.mode}.json").write_text(json.dumps(
        {"mode": args.mode, "params": params, "model": model, "seconds": round(time.time() - started)}, indent=1))


def tail_period(t, window=512, max_period=256, match=0.95):
    n = len(t)
    if n < window + max_period:
        return None
    for p in range(1, max_period + 1):
        same = sum(t[i] == t[i - p] for i in range(n - window, n))
        if same >= match * window:
            return p
    return None


def distinct4(t):
    grams = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return len(set(grams)) / len(grams) if grams else 1.0


def analyze(args):
    out = Path(args.out)
    prompts = pd.read_parquet(out / "prompts.parquet")[["id", "category", "sub_domain", "task_type", "max_tokens"]]
    summary, frames = {}, {}
    for mode in ("greedy", "sample"):
        r = pd.read_parquet(out / f"responses_{mode}.parquet").merge(prompts, on="id", validate="one_to_one")
        toks = r.token_ids.map(list)
        r["tokens"] = toks.map(len)
        r["cap"] = r.finish_reason == "length"
        r["tail_period"] = toks.map(tail_period)
        r["distinct4"] = toks.map(distinct4).round(4)
        r["loop"] = r.cap & r.tail_period.notna()
        frames[mode] = r

        def stats(g):
            return {"n": len(g), "loop_rate": round(g.loop.mean(), 4), "cap_rate": round(g.cap.mean(), 4),
                    "tail_cycle_rate": round(g.tail_period.notna().mean(), 4),
                    "median_tokens": float(g.tokens.median()), "p90_tokens": float(g.tokens.quantile(0.9)),
                    "mean_distinct4": round(g.distinct4.mean(), 4), "low_distinct4_rate": round((g.distinct4 < 0.5).mean(), 4)}
        summary[mode] = {"all": stats(r), "by_category": {c: stats(g) for c, g in r.groupby("category")},
                         "by_sub": {f"{c}/{s}": stats(g) for (c, s), g in r.groupby(["category", "sub_domain"])}}
        r.drop(columns=["token_ids"]).to_parquet(out / f"metrics_{mode}.parquet", index=False)
    g, s = frames["greedy"].set_index("id"), frames["sample"].set_index("id")
    summary["paired"] = {"loop_greedy_only": int((g.loop & ~s.loop).sum()), "loop_sample_only": int((~g.loop & s.loop).sum()),
                         "loop_both": int((g.loop & s.loop).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    # examples of greedy loops (tail of the text) for the report
    ex = frames["greedy"][frames["greedy"].loop].head(args.examples)
    lines = []
    for row in ex.itertuples():
        lines.append(f"### {row.id} ({row.category}/{row.sub_domain}, period {row.tail_period})\n\n```text\n...{row.text[-600:]}\n```\n")
    (out / "greedy_loop_examples.md").write_text("\n".join(lines) or "no greedy loops\n")
    print(json.dumps({m: summary[m]["all"] for m in ("greedy", "sample")}, indent=1))
    print(json.dumps(summary["paired"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "generate", "analyze"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["greedy", "sample"])
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--examples", type=int, default=12)
    a = ap.parse_args()
    {"select": select, "generate": generate, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
