"""Thinking-mode trajectory release `t0001-nemotron-100k` (user 2026-12-03): data for the long-horizon generator.

Qwen3-8B answers with thinking ON to Nemotron prompts (r0002-100k: math, code, stem, chat), sampled with the
model's recommended thinking settings, plus the same generation for the OOD v4 prompts.

    build_think_release.py select                      selection.parquet (no model calls)
    build_think_release.py generate --shard i/n --endpoint URL     resumable, one result line per finished row
    build_think_release.py package                     trajectory release + eval_splits.json + OOD parquet
    build_think_release.py stats                       token statistics (prompt / thinking / final answer)

Splits (seed 20261203), per Nemotron category, after removing duplicated prompts (exact thinking-prompt tokens):
- validation 150 and test 150, drawn (seeded shuffle) from r0002's validation split;
- train: 100,000 rows in total. r0002 repeats prompts (unique prompts: code 21,052, math 25,588 of 27,500 each), so
  equal 25,000 per category is impossible for code. Train therefore takes every remaining code prompt and fills the
  rest as evenly as availability allows (water-filling): code 20,752, math 25,288, stem 26,980, chat 26,980. Rows come
  from r0002's train split in release order, then the unused validation-split rows (seeded order).
  Val / test stay exactly equal: 150 + 150 per category. Totals: 100,000 train, 600 validation, 600 test.
- OOD v4: all 1,010 prompts of output/dflash-lora/ood-v4 (11 subsets).
No prompt appears twice anywhere (train / validation / test / OOD), checked on exact prompt tokens.

Decoding: temperature 0.6, top-p 0.95, top-k 20, min-p 0, seed 0 per request (Qwen3 generation_config.json, the
thinking-mode recommendation), max_tokens = min(32,768, 40,960 - prompt tokens). The prompt is the r0002 prompt with
the empty think block removed, i.e. exactly the chat template with thinking on.

Release layout (`local_campaign.read_trajectories` format, as n0002-full):
    datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k/<cat>/<cat>-NNNNN/{train,validation}.parquet
- subsets of 1,000 train rows per category (the last one partial); held-out rows (membership "validation") sit in
  subsets 0-5, 50 each: validation in {0, 2, 4}, test in {1, 3, 5}; every subset without exactly 1,000 train + 50
  held-out rows declares its expected_counts (as n0002-full);
- eval_splits.json (NEWMIX format) names which held-out subsets are validation and which are test;
- ood-v4/ood-<subset>-00000.parquet: the OOD v4 rows with thinking answers, in the OOD v4 column layout.
"""

import argparse
import glob
import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RELEASE = "t0001-nemotron-100k"
NEMO = ROOT / "datasets/eagle3-qwen3-8b-trajectories-v1/releases/r0002-100k"
OOD = ROOT / "output/dflash-lora/ood-v4"
WORK = ROOT / "output/dflash-lora/thinkdata" / RELEASE
TRAJ_ROOT = ROOT / "datasets/dyn-spec-qwen3-8b-thinking-v1"
TRAJ_REPO = "erdem-erdem/dyn-spec-qwen3-8b-thinking-v1"  # name only; nothing is pushed by this script
CATEGORIES = ("math", "code", "stem", "chat")
TRAIN_TOTAL, VAL_PER_CAT, TEST_PER_CAT = 100_000, 150, 150
TRAIN_PER_SUBSET, HELD_PER_SUBSET = 1000, 50
VAL_SUBSETS, TEST_SUBSETS = (0, 2, 4), (1, 3, 5)
SEED = 20261203
CONTEXT, MAX_TOKENS = 40960, 32768
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 0}
NOTHINK_SUFFIX = [151667, 271, 151668, 271]  # <think>\n\n</think>\n\n
THINK_END = 151668
IM_END = 151645
# Same hidden-state recipe and model ids as the v1/v2 releases, so the existing loader config matches. This block is a
# loader-compatibility field, not a property of this data: training on long rows must raise the sequence length.
HIDDEN = {"dtype": "bfloat16", "layer_ids": [2, 18, 33, 36], "sequence_length": 8192}
MODELS = {"target": "Qwen/Qwen3-8B", "drafter": "RedHatAI/Qwen3-8B-speculator.eagle3"}
REVISIONS = {"target_sha": "b968826d9c46dd6066d109eabc6255188de91218",
             "drafter_sha": "08610ffa01dd9f16731fe8f627b85905b6aa51c4",
             "dataset_sha": "789a044d6f305996098ef340b4264cfc022ed12a"}
SOURCE_REPO = "openeurollm/Nemotron-Post-Training-Dataset-v2-decontaminated"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def thinking_prompt(ids):
    """r0002 / OOD v4 prompts end with the empty think block of the thinking-off template; dropping it gives exactly the
    thinking-on template."""
    ids = list(map(int, ids))
    if ids[-4:] != NOTHINK_SUFFIX:
        raise ValueError(f"prompt does not end with the empty think block: {ids[-8:]}")
    return ids[:-4]


def split_think(token_ids):
    """(thinking tokens incl. </think>, final-answer tokens, closed) of one answer."""
    t = list(token_ids)
    if THINK_END in t:
        k = t.index(THINK_END) + 1
        return k, len(t) - k, True
    return len(t), 0, False


def tail_period(t, window=512, max_period=256, match=0.95):
    """Period of a repeating tail (a loop), or None. Same rule as the pilot (think_gen.py)."""
    n = len(t)
    if n < window + max_period:
        return None
    for p in range(1, max_period + 1):
        if sum(t[i] == t[i - p] for i in range(n - window, n)) >= match * window:
            return p
    return None


def allocate(avail, total):
    """Water-filling: as equal as possible per category, capped at availability. avail: {cat: n}."""
    if sum(avail.values()) < total:
        raise ValueError(f"only {sum(avail.values())} candidates for {total}")
    out, left, open_ = {}, total, sorted(avail, key=lambda c: avail[c])
    while open_:
        share = left // len(open_)
        c = open_[0]
        if avail[c] <= share:
            out[c] = avail[c]
        else:
            # every remaining category can take an equal share; spread the remainder over the first ones
            rem = left - share * len(open_)
            for j, c2 in enumerate(sorted(open_)):
                out[c2] = share + (1 if j < rem else 0)
            break
        left -= out[c]
        open_.pop(0)
    assert sum(out.values()) == total and all(out[c] <= avail[c] for c in out)
    return out


def held_out(cands, rng):
    """cands: DataFrame of one category (source_split 'train'/'validation', release order). Returns (val, test,
    train_order): VAL/TEST from the validation source split (seeded shuffle), then the train candidates in order."""
    val_pool = list(cands.index[cands.source_split == "validation"])
    rng.shuffle(val_pool)
    need = VAL_PER_CAT + TEST_PER_CAT
    if len(val_pool) < need:
        raise ValueError("not enough validation-split rows")
    train = list(cands.index[cands.source_split == "train"]) + val_pool[need:]
    return val_pool[:VAL_PER_CAT], val_pool[VAL_PER_CAT:need], train


def subset_layout(n_train, held):
    """Subset index per train row (blocks of TRAIN_PER_SUBSET, last one partial) and per held-out row
    ({'validation': [...], 'test': [...]}, HELD_PER_SUBSET per subset in VAL_SUBSETS / TEST_SUBSETS)."""
    train_sub = [k // TRAIN_PER_SUBSET for k in range(n_train)]
    held_sub = {}
    for split, subs in (("validation", VAL_SUBSETS), ("test", TEST_SUBSETS)):
        rows = held[split]
        if len(rows) != len(subs) * HELD_PER_SUBSET:
            raise ValueError(f"{split}: {len(rows)} rows for {len(subs)} subsets")
        held_sub[split] = [subs[j // HELD_PER_SUBSET] for j in range(len(rows))]
    return train_sub, held_sub


# ------------------------------------------------------------------------------------------------------- select
def select(_args):
    rng = random.Random(SEED)
    rows, seen, dup = [], {}, {}
    ood_rows = []
    for f in sorted(OOD.glob("ood-*-00000.parquet")):
        sub = f.name.removeprefix("ood-").removesuffix("-00000.parquet")
        t = pq.read_table(f, columns=["primary_id", "input_ids", "prompt_length", "row_id", "source_category",
                                      "prompt_format"]).to_pandas()
        for pos, r in enumerate(t.itertuples(index=False)):
            ids = thinking_prompt(r.input_ids[:r.prompt_length])
            ood_rows.append({"id": r.primary_id, "category": sub, "split": "ood", "source_split": "ood-v4",
                             "source_role": None, "prompt_token_ids": ids, "ood_row_id": str(r.row_id), "ood_order": pos,
                             "ood_source_category": r.source_category, "ood_prompt_format": r.prompt_format,
                             "source_aliases": None})
    ood_keys = {tuple(r["prompt_token_ids"]) for r in ood_rows}
    report = {"ood_rows": len(ood_rows), "ood_duplicate_prompts": len(ood_rows) - len(ood_keys)}
    seen = set(ood_keys)
    per_cat = {}
    for cat in CATEGORIES:
        frames = []
        for split in ("train", "validation"):
            for f in sorted(glob.glob(str(NEMO / cat / "*" / f"{split}.parquet"))):
                t = pq.read_table(f, columns=["primary_id", "input_ids", "prompt_length", "role",
                                              "source_aliases"]).to_pandas()
                t["source_split"] = split
                frames.append(t)
        c = pd.concat(frames, ignore_index=True)
        c["prompt_token_ids"] = [thinking_prompt(ids[:n]) for ids, n in zip(c.input_ids, c.prompt_length)]
        c["key"] = c.prompt_token_ids.map(tuple)
        n0 = len(c)
        in_ood = c.key.isin(ood_keys)
        in_other = c.key.isin(seen) & ~in_ood
        c = c[~c.key.isin(seen)]
        c = c[~c.key.duplicated(keep="first")]  # keeps the train-split copy (train files come first)
        seen |= set(c.key)
        report[cat] = {"candidates": n0, "dropped_ood_overlap": int(in_ood.sum()),
                       "dropped_other_category_overlap": int(in_other.sum()),
                       "dropped_duplicates": int(n0 - in_ood.sum() - in_other.sum() - len(c)), "unique": len(c)}
        per_cat[cat] = (c, *held_out(c, rng))
    quota = allocate({cat: len(v[3]) for cat, v in per_cat.items()}, TRAIN_TOTAL)
    for cat, (c, val, test, train) in per_cat.items():
        tr = train[:quota[cat]]
        report[cat].update({"train": len(tr), "validation": len(val), "test": len(test),
                            "train_from_validation_split": int((c.loc[tr].source_split == "validation").sum())})
        for split, idx in (("validation", val), ("test", test), ("train", tr)):
            for r in c.loc[idx].itertuples(index=False):
                rows.append({"id": r.primary_id, "category": cat, "split": split, "source_split": r.source_split,
                             "source_role": r.role, "prompt_token_ids": r.prompt_token_ids,
                             "source_aliases": [dict(x) for x in r.source_aliases]})
    df = pd.DataFrame(rows + ood_rows)
    assert df.id.is_unique, "duplicate ids"
    keys = df.prompt_token_ids.map(tuple)
    assert keys.is_unique, "duplicate prompts across splits"
    df["prompt_length"] = df.prompt_token_ids.map(len)
    df["max_tokens"] = (CONTEXT - df.prompt_length).clip(upper=MAX_TOKENS)
    assert (df.max_tokens > 0).all()
    df["prompt_sha256"] = [sha(json.dumps(list(map(int, k)))) for k in keys]
    # Subsets (Nemotron only); train rows keep release order inside each category.
    df["subset_id"], df["membership"] = None, None
    for cat in CATEGORIES:
        m = df.category == cat
        tr = df.index[m & (df.split == "train")]
        held = {s: list(df.index[m & (df.split == s)]) for s in ("validation", "test")}
        train_sub, held_sub = subset_layout(len(tr), held)
        df.loc[tr, "subset_id"] = [f"{cat}-{k:05d}" for k in train_sub]
        df.loc[tr, "membership"] = "train"
        for s in ("validation", "test"):
            df.loc[held[s], "subset_id"] = [f"{cat}-{k:05d}" for k in held_sub[s]]
            df.loc[held[s], "membership"] = "validation"
    # Generation order: every evaluation row first (val, test, OOD), then train; round-robin over shards by `row`.
    order = {"validation": 0, "test": 1, "ood": 2, "train": 3}
    df = df.sort_values(["split"], key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
    df["row"] = range(len(df))
    WORK.mkdir(parents=True, exist_ok=True)
    df.to_parquet(WORK / "selection.parquet", index=False)
    report["rows"] = df.groupby(["split", "category"]).size().rename("n").reset_index().to_dict("records")
    (WORK / "selection_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    print(df.groupby(["split", "category"]).size().unstack(fill_value=0).to_string())


# ----------------------------------------------------------------------------------------------------- generate
def load_responses(rdir):
    """{id: response} over every result file; a torn last line (crash mid-write) is ignored."""
    resp = {}
    for f in sorted(Path(rdir).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("token_ids"):
                resp[r["id"]] = r
    return resp


def poll_metrics(base, path, stop):
    import requests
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
                            name = k.split(":")[1]
                            rec[name] = rec.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                f.write(json.dumps(rec) + "\n")
                f.flush()
            except Exception:  # noqa: BLE001 -- best effort
                pass
            stop.wait(30)


def generate(args):
    import requests
    sel = pd.read_parquet(WORK / "selection.parquet", columns=["id", "row", "prompt_token_ids", "max_tokens"])
    i, n = map(int, args.shard.split("/"))
    sel = sel[sel.row % n == i].sort_values("row")
    rdir = WORK / "responses"
    rdir.mkdir(exist_ok=True)
    done = set(load_responses(rdir))
    todo = sel[~sel.id.isin(done)].to_dict("records")
    print(f"shard {i}/{n}: {len(sel)} rows, {len(sel) - len(todo)} done, {len(todo)} to go", flush=True)
    if not todo:
        print(f"SHARD DONE {i}/{n}", flush=True)
        return
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=args.workers + 8)
    session.mount("http://", adapter)
    model = session.get(f"{args.endpoint}/models", timeout=60).json()["data"][0]["id"]
    stop = threading.Event()
    threading.Thread(target=poll_metrics, daemon=True,
                     args=(args.endpoint.removesuffix("/v1"), WORK / f"metrics_shard{i}of{n}.jsonl", stop)).start()
    out = rdir / f"shard{i}of{n}-{int(time.time() * 1000)}.jsonl"
    fails = WORK / f"failures_shard{i}of{n}.jsonl"
    lock = threading.Lock()
    fh = open(out, "a")
    started = time.time()

    def one(rec):
        payload = {"model": model, "prompt": list(map(int, rec["prompt_token_ids"])), "max_tokens": int(rec["max_tokens"]),
                   "return_token_ids": True, "skip_special_tokens": False, **SAMPLING}
        err = None
        for attempt in range(5):
            try:
                t0 = time.time()
                r = session.post(f"{args.endpoint}/completions", json=payload, timeout=6 * 3600)
                r.raise_for_status()
                body = r.json()
                (choice,) = body["choices"]
                if not choice.get("token_ids"):
                    raise ValueError("no token ids")
                return {"id": rec["id"], "row": int(rec["row"]), "token_ids": choice["token_ids"],
                        "finish_reason": choice["finish_reason"], "usage": body.get("usage"),
                        "t_start": round(t0 - started, 1), "t_end": round(time.time() - started, 1)}
            except Exception as e:  # noqa: BLE001 -- retried, then logged; a rerun picks the row up
                err = repr(e)
                time.sleep(min(60, 10 * (attempt + 1)))
        return {"id": rec["id"], "row": int(rec["row"]), "error": err}

    n_ok = n_fail = gen_tokens = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, rec) for rec in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            with lock:
                if "error" in res:
                    n_fail += 1
                    with open(fails, "a") as ff:
                        ff.write(json.dumps(res) + "\n")
                else:
                    n_ok += 1
                    gen_tokens += len(res["token_ids"])
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
            if k % 200 == 0 or k == len(todo):
                el = time.time() - started
                print(f"shard {i}/{n}: {k}/{len(todo)} ok {n_ok} fail {n_fail} {el:.0f}s "
                      f"{gen_tokens / max(el, 1):.0f} tok/s ETA {el / k * (len(todo) - k):.0f}s", flush=True)
    fh.close()
    stop.set()
    print(f"SHARD DONE {i}/{n} ok {n_ok} fail {n_fail}", flush=True)
    if n_fail:
        raise SystemExit(f"{n_fail} rows failed; rerun the shard")


# ------------------------------------------------------------------------------------------------------ package
def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def meta(r, g):
    think, answer, closed = split_think(g["token_ids"])
    return {"finish_reason": g["finish_reason"], "decoding": "sample-thinking",
            "sampling_params": {**SAMPLING, "max_tokens": int(r.max_tokens),
                                "chat_template_kwargs": {"enable_thinking": True}},
            "usage": g.get("usage"), "split": r.split, "source_split": r.source_split, "source_role": r.source_role,
            "think_tokens": think, "answer_tokens": answer, "closed_think": closed}


def package(_args):
    import pyarrow as pa

    sel = pd.read_parquet(WORK / "selection.parquet")
    resp = load_responses(WORK / "responses")
    missing = set(sel.id) - set(resp)
    if missing:
        raise SystemExit(f"{len(missing)} rows lack responses")
    rel = TRAJ_ROOT / "releases" / RELEASE
    sel_sha = file_sha(WORK / "selection.parquet")
    stats = {}
    for cat in CATEGORIES:
        c = sel[sel.category == cat]
        subsets, artifacts, offset, tokens, sup = [], [], 0, 0, 0
        n_sub = -(-int((c.membership == "train").sum()) // TRAIN_PER_SUBSET)
        for k in range(n_sub):
            sid = f"{cat}-{k:05d}"
            ids = {}
            for membership in ("train", "validation"):
                part = c[(c.subset_id == sid) & (c.membership == membership)].sort_values("row")
                recs = []
                for r in part.itertuples(index=False):
                    g = resp[r.id]
                    prompt = list(map(int, r.prompt_token_ids))
                    seq = prompt + list(map(int, g["token_ids"]))
                    assert len(seq) <= CONTEXT, (r.id, len(seq))
                    recs.append({
                        "input_ids": seq, "loss_mask": [0] * len(prompt) + [1] * len(g["token_ids"]),
                        "seq_len": len(seq), "primary_id": r.id, "source_ids": [r.id], "category": cat,
                        "subset_id": sid, "prompt_length": len(prompt), "metadata": json.dumps(meta(r, g)),
                        "role": "bank", "membership": membership,
                        "source_aliases": list(r.source_aliases), "source_repo": SOURCE_REPO,
                        "source_revision": REVISIONS["dataset_sha"]})
                    tokens += len(seq)
                    sup += len(g["token_ids"])
                path = rel / cat / sid / f"{membership}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                schema = None if recs else pa.schema([("input_ids", pa.list_(pa.int64())), ("primary_id", pa.string())])
                pq.write_table(pa.Table.from_pylist(recs, schema=schema), path)
                artifacts.append({"path": str(path.relative_to(TRAJ_ROOT)), "bytes": path.stat().st_size,
                                  "sha256": file_sha(path), "repo": TRAJ_REPO})
                ids[membership] = (list(part.id), list(range(offset, offset + len(part))))
                offset += len(part)
            sub = {"id": sid, "role": "bank", "training_seed": None,
                   "train_ids": ids["train"][0], "train_indices": ids["train"][1],
                   "validation_ids": ids["validation"][0], "validation_indices": ids["validation"][1]}
            if (len(ids["train"][0]), len(ids["validation"][0])) != (TRAIN_PER_SUBSET, HELD_PER_SUBSET):
                sub["expected_counts"] = {"train": len(ids["train"][0]), "validation": len(ids["validation"][0])}
            subsets.append(sub)
        spec = {"dataset": {"source": SOURCE_REPO, "revision": REVISIONS["dataset_sha"], "configuration": "default",
                            "split": "train", "category": cat, "sample_limit": None, "prompts_from": "r0002-100k"},
                "hidden_states": HIDDEN,
                "models": {**MODELS, **REVISIONS, "target_revision": REVISIONS["target_sha"],
                           "drafter_revision": REVISIONS["drafter_sha"]},
                "responses": {"decoding": "sample-thinking", **SAMPLING, "max_tokens": MAX_TOKENS, "context": CONTEXT,
                              "enable_thinking": True}}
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
        print(cat, stats[cat], flush=True)
    # eval_splits.json (NEWMIX format)
    ev = {"release": RELEASE, "seed": SEED, "rows_per_subset": HELD_PER_SUBSET, "counts": ["validation", "test"],
          "excluded_candidates": 0, "check": ["prompt_tokens_unique_across_splits"], "subsets": {}}
    held = sel[sel.membership == "validation"].sort_values("row")
    for sid, g in held.groupby("subset_id", sort=True):
        role = g.split.iloc[0]
        assert (g.split == role).all()
        ev["subsets"][sid] = {"role": role, "candidates": len(g), "eligible": len(g),
                              "rows": [{"primary_id": r.id, "prompt_sha256": r.prompt_sha256}
                                       for r in g.itertuples(index=False)]}
    (rel / "eval_splits.json").write_text(json.dumps(ev, indent=1))
    # OOD v4 with thinking answers, in the OOD v4 layout
    ood = sel[sel.split == "ood"]
    (rel / "ood-v4").mkdir(parents=True, exist_ok=True)
    ood_files = []
    for sub, g in ood.groupby("category", sort=True):
        recs = []
        for r in g.sort_values("ood_order").itertuples(index=False):
            gg = resp[r.id]
            prompt = list(map(int, r.prompt_token_ids))
            seq = prompt + list(map(int, gg["token_ids"]))
            recs.append({"input_ids": seq, "loss_mask": [0] * len(prompt) + [1] * len(gg["token_ids"]),
                         "seq_len": len(seq), "prompt_length": len(prompt), "primary_id": r.id,
                         "row_id": r.ood_row_id, "source_category": r.ood_source_category,
                         "prompt_format": r.ood_prompt_format, "finish_reason": gg["finish_reason"],
                         "metadata": json.dumps(meta(r, gg))})
        path = rel / "ood-v4" / f"ood-{sub}-00000.parquet"
        pq.write_table(pa.Table.from_pylist(recs), path)
        ood_files.append({"path": str(path.relative_to(TRAJ_ROOT)), "rows": len(recs), "bytes": path.stat().st_size,
                          "sha256": file_sha(path)})
    (rel / "ood-v4" / "manifest.json").write_text(json.dumps(
        {"source": "output/dflash-lora/ood-v4 (prompts; see its manifest.json for sources and contamination)",
         "responses": {"decoding": "sample-thinking", **SAMPLING, "max_tokens": MAX_TOKENS, "context": CONTEXT,
                       "enable_thinking": True}, "files": ood_files}, indent=1))
    stats["_length_capped"] = int(sum(resp[i]["finish_reason"] == "length" for i in sel.id))
    stats["_ood_rows"] = int(len(ood))
    (rel / "release_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


# -------------------------------------------------------------------------------------------------------- stats
def stats(_args):
    sel = pd.read_parquet(WORK / "selection.parquet", columns=["id", "category", "split", "prompt_length", "max_tokens"])
    resp = load_responses(WORK / "responses")
    rows = []
    for r in sel.itertuples(index=False):
        g = resp.get(r.id)
        if g is None:
            continue
        t = g["token_ids"]
        think, answer, closed = split_think(t)
        cap = g["finish_reason"] == "length"
        rows.append({"id": r.id, "category": r.category, "split": r.split, "prompt": r.prompt_length,
                     "think": think, "answer": answer, "generated": len(t), "total": r.prompt_length + len(t),
                     "closed_think": closed, "cap": cap, "loop": bool(cap and tail_period(t) is not None),
                     "ends_im_end": bool(t and t[-1] == IM_END)})
    d = pd.DataFrame(rows)
    d.to_parquet(WORK / "lengths.parquet", index=False)
    group = d.split.map(lambda s: "ood" if s == "ood" else "nemotron")
    out = {"rows_with_response": len(d), "rows_selected": len(sel), "groups": {}}

    def summ(x):
        q = lambda s: {"sum": int(s.sum()), "mean": round(float(s.mean()), 1), "p10": float(s.quantile(.1)),
                       "p50": float(s.median()), "p90": float(s.quantile(.9)), "p99": float(s.quantile(.99)),
                       "max": int(s.max())}
        gen = x.generated.sum()
        return {"n": len(x), "prompt": q(x.prompt), "think": q(x.think), "answer": q(x.answer),
                "generated": q(x.generated), "total": q(x.total),
                "share_of_all_tokens": {k: round(float(x[k].sum() / x.total.sum()), 4) for k in ("prompt", "think", "answer")},
                "think_share_of_generated": round(float(x.think.sum() / gen), 4) if gen else None,
                "cap_rate": round(float(x.cap.mean()), 4), "loop_rate": round(float(x.loop.mean()), 4),
                "unclosed_think_rate": round(float((~x.closed_think).mean()), 4),
                "generated_over": {f">{k // 1024}K": round(float((x.generated > k).mean()), 4)
                                   for k in (4096, 8192, 16384, 32000)}}

    for (gname, split), x in d.groupby([group, d.split]):
        out["groups"].setdefault(gname, {})[split] = {"all": summ(x), **{c: summ(y) for c, y in x.groupby("category")}}
    (WORK / "stats.json").write_text(json.dumps(out, indent=1))
    # Compact table
    lines = ["| split | category | n | prompt mean | thinking mean | answer mean | generated p50 | p90 | thinking share | > 8K | > 16K | cap | loop | unclosed |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in out["groups"].values():
        for split, cats in g.items():
            for cat, s in cats.items():
                lines.append(f"| {split} | {cat} | {s['n']:,} | {s['prompt']['mean']:,.0f} | {s['think']['mean']:,.0f} | "
                             f"{s['answer']['mean']:,.0f} | {s['generated']['p50']:,.0f} | {s['generated']['p90']:,.0f} | "
                             f"{s['think_share_of_generated']:.1%} | {s['generated_over']['>8K']:.1%} | "
                             f"{s['generated_over']['>16K']:.1%} | {s['cap_rate']:.1%} | {s['loop_rate']:.1%} | "
                             f"{s['unclosed_think_rate']:.1%} |")
    (WORK / "stats_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "generate", "package", "stats"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args()
    {"select": select, "generate": generate, "package": package, "stats": stats}[a.cmd](a)


if __name__ == "__main__":
    main()
