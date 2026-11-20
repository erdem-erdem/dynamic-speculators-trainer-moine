"""OOD v4 (user 2026-11-20): the out-of-distribution evaluation set for the NEWMIX runs.

    build_ood_v4.py select --out output/dflash-lora/ood-v4
    build_ood_v4.py build  --out output/dflash-lora/ood-v4 --endpoint http://127.0.0.1:8010/v1 \\
        --provenance-dir output/dflash-lora/ood-v4.provenance/vllm

Benchmarks (pinned revisions below), prompts as the single user turn of the Qwen3 chat template, thinking off:
- RedHatAI/speculator_benchmarks (SpecBench-style): MT-Bench (`question`), translation, summarization, qa,
  math_reasoning, rag: 80 each (all rows); HumanEval 100 of 164;
- openai/gsm8k test 100 (prompts equal to a math_reasoning prompt after normalisation are skipped);
- HuggingFaceH4/MATH-500 100; math-ai/aime25 30 (all); google-research-datasets/mbpp sanitized test 100
  (prompt + its asserts, as the MBPP paper); livecodebench/code_generation_lite release v6 (2025 problems) 100
  (LiveCodeBench's own prompt wording).
Selection: the fork's seeded round-robin over source categories (`serving.validation.sample_domain`, seed 42), then
the first N rows that pass the contamination check: no word 13-gram (or, for prompts under 13 words, the whole
normalised prompt) shared with any prompt of the dyn-spec dataset's train split (1,195,092 rows). Hitting prompts
are replaced by the next rows of the order and listed in `contamination.json`.
Answers: Qwen3-8B (`launch_vllm.py responses`), r0001 sampling (T 0.7, top-p 0.8, top-k 20, seed 0), at most
min(1024, 8192 - prompt) tokens (user 2026-11-20). Output: the `speculators.generator.ood_set` format (version 2;
`with_ood` / `fill_activation_store.py --ood` read it), subsets `ood-<name>-00000`.
"""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / "models/qwen3-8b"
TRAIN = ROOT / "new_training_resources/data/final/v4_refined_pool/train.parquet"
SEED = 42
CONTEXT, MAX_TOKENS = 8192, 1024
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0}
RH = ("RedHatAI/speculator_benchmarks", "2ae86affa2cb97a972b7fc681dd51c04fbff083e")
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"),
    "livecodebench": ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"),
}
COUNTS = {"mt-bench": 80, "translation": 80, "summarization": 80, "qa": 80, "math-reasoning": 80, "rag": 80,
          "humaneval": 100, "gsm8k": 100, "math500": 100, "aime25": 30, "mbpp": 100, "livecodebench": 100}
LCB_SYSTEMLESS = ("You will be given a question (problem specification) and will generate a correct Python program "
                  "that matches the specification and passes all tests.\n\nQuestion: {q}\n\n")
LCB_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{s}\n```\n\n"
LCB_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
             "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
             "it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")
WORD = re.compile(r"\w+")
CONTAINMENT = 0.4  # set from the inspected pairs: >= 0.4 copies or same-template rewrites, below mostly boilerplate


def words(text):
    return WORD.findall(text.lower())


def grams(text, n=13):
    w = words(text)
    if len(w) < n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def dl(repo, rev, path):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, path, repo_type="dataset", revision=rev)


def jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def candidates():
    """{name: [ {row_id, subset, text} in sample_domain order ]}, plus source records."""
    from speculators.generator.serving.validation import sample_domain

    out, sources = {}, []

    def add(name, rows, repo, rev, file):
        out[name] = sample_domain(rows, 0, SEED)
        sources.append({"name": name, "repo": repo, "revision": rev, "file": file, "rows": len(rows)})

    for name, file in (("mt-bench", "question"), ("translation", "translation"), ("summarization", "summarization"),
                       ("qa", "qa"), ("math-reasoning", "math_reasoning"), ("rag", "rag"), ("humaneval", "HumanEval")):
        rows = jsonl(dl(*RH, f"{file}.jsonl"))
        add(name, [{"row_id": f"{file}/{i:05d}/{r.get('task_id', r.get('question_id', i))}",
                    "subset": str(r.get("category") or name), "text": r["prompt"], "core": r["prompt"]}
                   for i, r in enumerate(rows)],
            *RH, f"{file}.jsonl")
    mr = {" ".join(words(r["text"])) for r in out["math-reasoning"]}
    g = pd.read_parquet(dl(*SOURCES["gsm8k"], "main/test-00000-of-00001.parquet"))
    add("gsm8k", [{"row_id": f"gsm8k/test/{i:05d}", "subset": "gsm8k", "text": q, "core": q} for i, q in enumerate(g.question)
                  if " ".join(words(q)) not in mr], *SOURCES["gsm8k"], "main/test-00000-of-00001.parquet")
    m5 = jsonl(dl(*SOURCES["math500"], "test.jsonl"))
    add("math500", [{"row_id": f"math500/{r['unique_id']}", "subset": r["subject"], "text": r["problem"],
                    "core": r["problem"]} for r in m5],
        *SOURCES["math500"], "test.jsonl")
    a = jsonl(dl(*SOURCES["aime25"], "test.jsonl"))
    add("aime25", [{"row_id": f"aime25/{r['id']}", "subset": "aime25", "text": r["problem"],
                   "core": r["problem"]} for r in a],
        *SOURCES["aime25"], "test.jsonl")
    mb = pd.read_parquet(dl(*SOURCES["mbpp"], "sanitized/test-00000-of-00001.parquet"))
    add("mbpp", [{"row_id": f"mbpp/sanitized/{r.task_id}", "subset": "mbpp",
                  "text": f"{r.prompt}\nYour code should pass these tests:\n\n" + "\n".join(r.test_list),
                  "core": r.prompt}
                 for r in mb.itertuples()], *SOURCES["mbpp"], "sanitized/test-00000-of-00001.parquet")
    lcb = jsonl(dl(*SOURCES["livecodebench"], "test6.jsonl"))
    add("livecodebench", [{"row_id": f"lcb/v6/{r['question_id']}", "subset": f"{r['platform']}-{r['difficulty']}",
                           "text": LCB_SYSTEMLESS.format(q=r["question_content"])
                           + (LCB_STARTER.format(s=r["starter_code"]) if r["starter_code"] else LCB_STDIN),
                           "core": r["question_content"]}
                          for r in lcb], *SOURCES["livecodebench"], "test6.jsonl")
    return out, sources


def select(args):
    from transformers import AutoTokenizer

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    cands, sources = candidates()
    # Contamination (pairwise): any shared word 13-gram of the benchmark's own problem text (`core`, without
    # template wrappers) makes a train prompt a candidate; the OOD prompt is contaminated when >= CONTAINMENT of
    # its word 5-grams occur in one train prompt (a copy or a near-copy with a few numbers changed). Single shared
    # 13-grams are mostly answer-format or task boilerplate (AIME "relatively prime positive integers. Find m+n",
    # LiveCodeBench "You are given a sequence A = (A_1, ...)"), so they do not count on their own.
    keys, core5 = {}, {}
    for name, rows in cands.items():
        for r in rows:
            core5[r["row_id"]] = grams(r["core"], 5)
            for k in grams(r["core"]):
                keys.setdefault(k, set()).add(r["row_id"])
    train = pd.read_parquet(TRAIN, columns=["id", "prompt_text"])
    pairs = {}
    for tid, text in zip(train.id, train.prompt_text, strict=True):
        w = words(text)
        gs = {" ".join(w[i:i + 13]) for i in range(max(1, len(w) - 12))} if w else set()
        gs.add(" ".join(w))
        rids = set().union(*(keys[k] for k in gs & keys.keys())) if gs & keys.keys() else set()
        if rids:
            t5 = grams(text, 5)
            for rid in rids:
                score = len(core5[rid] & t5) / max(1, len(core5[rid]))
                if score > pairs.get(rid, (0.0, None))[0]:
                    pairs[rid] = (score, tid)
    hits = {rid: [tid] for rid, (score, tid) in pairs.items() if score >= CONTAINMENT}
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    selected, report = [], {}
    for name, rows in cands.items():
        chosen, skipped = [], []
        for r in rows:
            if len(chosen) == COUNTS[name]:
                break
            if r["row_id"] in hits:
                skipped.append({"row_id": r["row_id"], "train_id": hits[r["row_id"]][0],
                                "containment": round(pairs[r["row_id"]][0], 3)})
                continue
            chosen.append(r)
        if len(chosen) < COUNTS[name]:
            print(f"WARNING {name}: only {len(chosen)} clean prompts < {COUNTS[name]}")
        for r in chosen:
            text = tok.apply_chat_template([{"role": "user", "content": r["text"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(text, add_special_tokens=False)
            selected.append({**r, "benchmark": name, "prompt_token_ids": ids,
                             "max_tokens": min(MAX_TOKENS, CONTEXT - len(ids))})
        report[name] = {"candidates": len(rows), "selected": len(chosen), "skipped_contaminated": skipped,
                        "shared_13gram_candidates": sum(r["row_id"] in pairs for r in rows),
                        "max_containment_selected": round(max((pairs.get(r["row_id"], (0.0,))[0] for r in chosen),
                                                              default=0.0), 3)}
    out.with_name(out.name + ".pending").mkdir(parents=True, exist_ok=True)
    work = out.with_name(out.name + ".pending")
    pd.DataFrame(selected).to_parquet(work / "prompts.parquet", index=False)
    (work / "contamination.json").write_text(json.dumps(
        {"method": "candidate train prompts share a word 13-gram with the benchmark problem text; contaminated if "
                   f">= {CONTAINMENT} of its word 5-grams occur in one train prompt", "train_rows": len(train),
         "benchmarks": report,
         "pairs_containment_ge_0.2": {rid: [round(sc, 3), tid] for rid, (sc, tid) in sorted(pairs.items())
                                      if sc >= 0.2}}, indent=1))
    (work / "sources.json").write_text(json.dumps(sources, indent=1))
    print({k: (v["selected"], len(v["skipped_contaminated"])) for k, v in report.items()})


def build(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from speculators.generator.activation_store import check_extraction_provenance
    from speculators.provenance import find_repo_root, require_git_sha

    out = Path(args.out)
    work = out.with_name(out.name + ".pending")
    server = check_extraction_provenance(Path(args.provenance_dir))
    prompts = pd.read_parquet(work / "prompts.parquet").to_dict("records")
    session = requests.Session()
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]

    def one(rec):
        payload = {"model": model, "prompt": list(map(int, rec["prompt_token_ids"])),
                   "max_tokens": int(rec["max_tokens"]), "return_token_ids": True, **SAMPLING}
        r = session.post(f"{args.endpoint}/completions", json=payload, timeout=3600)
        r.raise_for_status()
        (choice,) = r.json()["choices"]
        return {"token_ids": choice["token_ids"], "finish_reason": choice["finish_reason"]}

    started = time.time()
    with ThreadPoolExecutor(128) as pool:
        responses = list(pool.map(one, prompts))
    subsets = {}
    for name in COUNTS:
        rows = []
        for rec, resp in zip(prompts, responses, strict=True):
            if rec["benchmark"] != name:
                continue
            prompt = list(map(int, rec["prompt_token_ids"]))
            ids = prompt + list(resp["token_ids"])
            rows.append({"input_ids": ids, "loss_mask": [0] * len(prompt) + [1] * len(resp["token_ids"]),
                         "seq_len": len(ids), "prompt_length": len(prompt),
                         "primary_id": hashlib.sha256(f"ood-v4/{rec['row_id']}".encode()).hexdigest(),
                         "row_id": rec["row_id"], "source_category": rec["subset"], "prompt_format": "chat",
                         "finish_reason": resp["finish_reason"]})
        sub = f"ood-{name}-00000"
        path = work / f"{sub}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        subsets[sub] = {"benchmark": name, "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows),
                        "truncated": sum(r["finish_reason"] == "length" for r in rows)}
    manifest = {
        "version": 2, "dataset": {"id": "ood-v4", "sources": json.loads((work / "sources.json").read_text())},
        "selection": {"counts": COUNTS, "seed": SEED, "method": "seeded_source_category_round_robin + 13-gram clean",
                      "chat_template": {"enable_thinking": False}},
        "sampling": {**SAMPLING, "max_tokens": MAX_TOKENS}, "context_length": CONTEXT, "subsets": subsets,
        "provenance": {"git_sha": require_git_sha(find_repo_root(Path(__file__))), "server": server,
                       "target": "Qwen/Qwen3-8B", "tokenizer": str(TOKENIZER), "seconds": round(time.time() - started)},
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    work.rename(out)
    print(json.dumps({k: (v["rows"], v["truncated"]) for k, v in subsets.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--provenance-dir")
    a = ap.parse_args()
    {"select": select, "build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
