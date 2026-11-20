"""NEWMIX trajectory release from the 6-domain dyn-spec prompt dataset (user 2026-11-20).

Writes a local trajectory release in the r0001 / r0002 format that `local_campaign.read_trajectories` reads:

    <root>/releases/<release>/<category>/data.json
    <root>/releases/<release>/<category>/<category>-NNNNN/{train,validation}.parquet

Steps (each resumable):
    build_release.py select   --release R           row membership (no model calls)
    build_release.py generate --release R --shard i/n --endpoint URL --decoding greedy|sample
    build_release.py package  --release R           parquet + data.json from the responses

Membership (seed 20261120):
- categories math, code, science, chat, roleplay, formal (dataset domains math, coding, science, general_chat,
  persona_roleplay, formal_structured);
- train: per category the first SUBSETS x 1,000 rows of the dataset's train split by `sample_order` (the curation's
  topic round-robin order); formal interleaves SQL / Lean / TikZ so every prefix has equal thirds;
  subset k holds train rows [k*1000, (k+1)*1000), so the first 4 subsets (24K) are a subset of all 17 (102K);
- held-out part of each subset: VAL_PER_SUBSET rows, stratified by sub-domain (seeded shuffle inside each sub-domain,
  then round-robin over sub-domains, so every prefix is as equal as availability allows). Subsets 1, 3, 5, 7 take
  rows from the dataset's test split, all others from its validation split, in the order 0, 2, 4, 6, 8, ..., 16.
  Evaluation (user 2026-11-20): main = validation {0, 2} / test {1, 3} (100 per category each); extended =
  validation {0, 2, 4, 6} / test {1, 3, 5, 7} (200 each); the main sets are the extended sets' first halves.
  (v1 of the selection, kept as selection_v1.parquet, drew random held-out rows with test subsets {1, 3}; its
  responses are reused by row id.)
Responses: Qwen3-8B via `launch_vllm.py responses` (chat template, thinking off), cap min(4096, 8192 - prompt).
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "new_training_resources/data/final/v4_refined_pool"
TOKENIZER = ROOT / "models/qwen3-8b"
TRAJ_ROOT = ROOT / "datasets/dyn-spec-qwen3-8b-trajectories-v2"
WORK = ROOT / "output/dflash-lora/newmix/release-work"
DATASET_REPO = "erdem-erdem/dyn-spec-train-1.4M-decontaminated"
DATASET_REV = "ecc8ccffd683f3b9c5991af39d6857b4b5e11464"
TRAJ_REPO = "erdem-erdem/dyn-spec-qwen3-8b-trajectories-v2"
CATEGORIES = {"math": "math", "coding": "code", "science": "science", "general_chat": "chat",
              "persona_roleplay": "roleplay", "formal_structured": "formal"}
SUBSETS = 17
TRAIN_PER_SUBSET = 1000
VAL_PER_SUBSET = 50
TEST_SUBSETS = (1, 3, 5, 7)
VAL_ORDER = tuple(k for k in range(SUBSETS) if k not in TEST_SUBSETS)
SEED = 20261120
CONTEXT, MAX_TOKENS = 8192, 4096
DECODING = {"greedy": {"temperature": 0.0, "seed": 0},
            "sample": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0}}
# Pinned like the r0002 release (target weights checked by launch_vllm provenance).
REVISIONS = {"target_sha": "b968826d9c46dd6066d109eabc6255188de91218",
             "drafter_sha": "08610ffa01dd9f16731fe8f627b85905b6aa51c4", "dataset_sha": DATASET_REV}
HIDDEN = {"dtype": "bfloat16", "layer_ids": [2, 18, 33, 36], "sequence_length": 8192}
MODELS = {"target": "Qwen/Qwen3-8B", "drafter": "RedHatAI/Qwen3-8B-speculator.eagle3"}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def interleave(d, n, rng=None):
    """n rows of d; formal: round-robin over sub-domains (sql, lean, tikz) in d's order."""
    if d.domain.iloc[0] != "formal_structured":
        return d.head(n)
    groups = [g for _, g in sorted(d.groupby("sub_domain"))]
    out, i = [], 0
    iters = [iter(g.index) for g in groups]
    while len(out) < n:
        out.append(next(iters[i % len(iters)]))
        i += 1
    return d.loc[out]


def stratified(h, seed):
    """All rows of h: seeded shuffle within each sub-domain, then round-robin over the sorted sub-domains."""
    queues = [list(g.sample(frac=1.0, random_state=seed).index) for _, g in sorted(h.groupby("sub_domain"))]
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return h.loc[out]


def select(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    cols = ["id", "domain", "sub_domain", "messages", "sample_order", "task_type", "license", "source_dataset"]
    splits = {s: pd.read_parquet(DATA / f"{s}.parquet", columns=cols) for s in ("train", "validation", "test")}
    rows = []
    for c_i, (dom, cat) in enumerate(CATEGORIES.items()):
        tr = interleave(splits["train"][splits["train"].domain == dom].sort_values("sample_order"),
                        SUBSETS * TRAIN_PER_SUBSET)
        holds = {s: stratified(splits[s][splits[s].domain == dom], SEED + c_i) for s in ("validation", "test")}
        need = {"test": len(TEST_SUBSETS) * VAL_PER_SUBSET, "validation": len(VAL_ORDER) * VAL_PER_SUBSET}
        held = {}
        for src, order in (("test", TEST_SUBSETS), ("validation", VAL_ORDER)):
            for j, k in enumerate(order):
                held[k] = holds[src].iloc[j * VAL_PER_SUBSET:(j + 1) * VAL_PER_SUBSET]
        for k in range(SUBSETS):
            part = tr.iloc[k * TRAIN_PER_SUBSET:(k + 1) * TRAIN_PER_SUBSET]
            src = "test" if k in TEST_SUBSETS else "validation"
            vpart = held[k]
            assert len(part) == TRAIN_PER_SUBSET and len(vpart) == VAL_PER_SUBSET, (cat, k)
            for membership, frame, source_split in (("train", part, "train"), ("validation", vpart, src)):
                for r in frame.itertuples(index=False):
                    rows.append({"id": r.id, "category": cat, "subset_id": f"{cat}-{k:05d}", "membership": membership,
                                 "source_split": source_split, "domain": r.domain, "sub_domain": r.sub_domain,
                                 "task_type": r.task_type, "license": r.license, "source_dataset": r.source_dataset,
                                 "messages": [{"role": m["role"], "content": m["content"]} for m in r.messages]})
        assert all(len(v) == VAL_PER_SUBSET for v in held.values()), cat
    df = pd.DataFrame(rows)
    assert df.id.is_unique
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in df.messages]
    df["prompt_token_ids"] = [tok.encode(t, add_special_tokens=False) for t in texts]
    df["prompt_length"] = df.prompt_token_ids.map(len)
    df["max_tokens"] = (CONTEXT - df.prompt_length).clip(upper=MAX_TOKENS)
    assert (df.max_tokens > 0).all()
    df["primary_id"] = [sha(f"{DATASET_REPO}@{DATASET_REV}/{i}") for i in df.id]
    df["row"] = range(len(df))
    out = WORK / args.release
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "selection.parquet", index=False)
    print(df.groupby(["category", "membership"]).size().unstack().to_string())
    print(df[df.category == "formal"].groupby(["membership", "sub_domain"]).size().to_string())


def generate(args):
    out = WORK / args.release
    sel = pd.read_parquet(out / "selection.parquet", columns=["id", "row", "prompt_token_ids", "max_tokens"])
    i, n = map(int, args.shard.split("/"))
    sel = sel[sel.row % n == i]
    rdir = out / f"responses-{args.decoding}"
    rdir.mkdir(exist_ok=True)
    done = set(load_responses(out, args.decoding))
    todo = sel[~sel.id.isin(done)].to_dict("records")
    print(f"shard {i}/{n}: {len(sel)} rows, {len(done)} done, {len(todo)} to go", flush=True)
    session = requests.Session()
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]
    params = DECODING[args.decoding]

    def one(rec):
        payload = {"model": model, "prompt": list(map(int, rec["prompt_token_ids"])),
                   "max_tokens": int(rec["max_tokens"]), "return_token_ids": True, **params}
        for attempt in range(5):
            try:
                r = session.post(f"{args.endpoint}/completions", json=payload, timeout=3600)
                r.raise_for_status()
                body = r.json()
                (choice,) = body["choices"]
                if not choice.get("token_ids"):
                    raise ValueError("no token ids")
                return {"id": rec["id"], "row": int(rec["row"]), "token_ids": choice["token_ids"],
                        "finish_reason": choice["finish_reason"], "usage": body.get("usage")}
            except Exception:  # noqa: BLE001 -- retried, then raised
                if attempt == 4:
                    raise
                time.sleep(10)

    started = time.time()
    chunk = 2000
    for c in range(0, len(todo), chunk):
        part = todo[c:c + chunk]
        with ThreadPoolExecutor(args.workers) as pool:
            res = list(pool.map(one, part))
        f = rdir / f"{args.tag}shard{i}of{n}-{int(time.time() * 1000)}.jsonl"
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in res))
        tmp.rename(f)
        el = time.time() - started
        k = c + len(part)
        print(f"shard {i}/{n}: {k}/{len(todo)} {el:.0f}s ETA {el / k * (len(todo) - k):.0f}s", flush=True)
    print(f"SHARD DONE {i}/{n}", flush=True)


def load_responses(out, decoding):
    """{row id: response} over every chunk; v1 chunks (no id) map their row number through selection_v1.parquet."""
    v1 = out / "selection_v1.parquet"
    v1_ids = pd.read_parquet(v1, columns=["row", "id"]).set_index("row").id.to_dict() if v1.exists() else {}
    resp = {}
    for f in sorted((out / f"responses-{decoding}").glob("*.jsonl")):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                resp[r.get("id") or v1_ids[r["row"]]] = r
    return resp


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def package(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = WORK / args.release
    sel = pd.read_parquet(out / "selection.parquet")
    resp = load_responses(out, args.decoding)
    missing = set(sel.id) - set(resp)
    if missing:
        raise SystemExit(f"{len(missing)} rows lack responses")
    params = DECODING[args.decoding]
    rel = TRAJ_ROOT / "releases" / args.release
    stats = {}
    for cat in CATEGORIES.values():
        c = sel[sel.category == cat]
        subsets, artifacts, offset, tokens, sup = [], [], 0, 0, 0
        for k in range(SUBSETS):
            sid = f"{cat}-{k:05d}"
            ids = {}
            for membership, split in (("train", "train"), ("validation", "validation")):
                part = c[(c.subset_id == sid) & (c.membership == membership)]
                recs = []
                for r in part.itertuples(index=False):
                    g = resp[r.id]
                    prompt = list(map(int, r.prompt_token_ids))
                    ids_ = prompt + list(g["token_ids"])
                    assert len(ids_) <= CONTEXT
                    recs.append({
                        "input_ids": ids_, "loss_mask": [0] * len(prompt) + [1] * len(g["token_ids"]),
                        "seq_len": len(ids_), "primary_id": r.primary_id, "source_ids": [r.id], "category": cat,
                        "subset_id": sid, "prompt_length": len(prompt),
                        "metadata": json.dumps({"finish_reason": g["finish_reason"], "decoding": args.decoding,
                                                "sampling_params": {**params, "max_tokens": int(r.max_tokens),
                                                                    "chat_template_kwargs": {"enable_thinking": False}},
                                                "usage": g.get("usage"), "domain": r.domain,
                                                "sub_domain": r.sub_domain, "task_type": r.task_type,
                                                "source_split": r.source_split}),
                        "role": "bank", "membership": membership, "license": r.license,
                        "source_dataset": r.source_dataset, "source_repo": DATASET_REPO,
                        "source_revision": DATASET_REV})
                    tokens += len(ids_)
                    sup += len(g["token_ids"])
                path = rel / cat / sid / f"{split}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(recs), path)
                artifacts.append({"path": str(path.relative_to(TRAJ_ROOT)), "bytes": path.stat().st_size,
                                  "sha256": file_sha(path), "repo": TRAJ_REPO})
                ids[split] = (list(part.primary_id), list(range(offset, offset + len(part))))
                offset += len(part)
            subsets.append({"id": sid, "role": "bank", "training_seed": None,
                            "train_ids": ids["train"][0], "train_indices": ids["train"][1],
                            "validation_ids": ids["validation"][0], "validation_indices": ids["validation"][1]})
        spec = {"dataset": {"source": DATASET_REPO, "revision": DATASET_REV, "configuration": "default",
                            "split": "train", "category": cat, "sample_limit": None},
                "hidden_states": HIDDEN, "models": {**MODELS, **REVISIONS,
                                                    "target_revision": REVISIONS["target_sha"],
                                                    "drafter_revision": REVISIONS["drafter_sha"]},
                "responses": {"decoding": args.decoding, **params, "max_tokens": MAX_TOKENS, "context": CONTEXT,
                              "enable_thinking": False}}
        sel_sha = file_sha(out / "selection.parquet")
        manifest = {"version": 1, "category": cat, "cache_spec": spec,
                    "cache_fingerprint": sha(json.dumps(spec, sort_keys=True)),
                    "prepared_fingerprint": sha(json.dumps({"spec": spec, "selection": sel_sha,
                                                            "artifacts": [a["sha256"] for a in artifacts]},
                                                           sort_keys=True)),
                    "revisions": REVISIONS, "subsets": subsets, "examples": offset, "tokens": tokens,
                    "supervised_tokens": sup, "prepared": True, "root": ".", "data_path": "data",
                    "hidden_states_path": "hidden_states", "selection_sha256": sel_sha,
                    "partition_stats": {"selected_prompts": offset}}
        (rel / cat / "data.json").write_text(json.dumps({"version": 1, "stage": "data", "manifest": manifest,
                                                          "artifacts": artifacts, "provenance": []}, indent=1))
        stats[cat] = {"examples": offset, "tokens": tokens, "supervised_tokens": sup}
    cap = sum(resp[i]["finish_reason"] == "length" for i in sel.id)
    stats["_length_capped"] = cap
    (rel / "release_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "generate", "package"])
    ap.add_argument("--release", required=True)
    ap.add_argument("--decoding", choices=list(DECODING))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--tag", default="", help="chunk file prefix (e.g. v2- for the selection-v2 top-up)")
    a = ap.parse_args()
    {"select": select, "generate": generate, "package": package}[a.cmd](a)


if __name__ == "__main__":
    main()
