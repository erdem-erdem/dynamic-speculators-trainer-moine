"""LHTRAIN Track A (2026-12-04): cut-point release `t0001-cut-v1`, derived from `t0001-nemotron-100k`.

    build_cut_release.py            # writes datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-cut-v1 (local only)

Each row of the source release (train and held-out) becomes ONE "virtual row" for the refreshing generator
(dflash_port/lhtrain/PLAN.md D10-D12):

- refresh period P in {256, 512, 1024, 2048}, equal rows per P: a seeded permutation of all rows of a membership
  (train / held-out) assigns P round-robin, so the counts differ by at most one;
- refresh point c, uniform over {0, P, 2P, ...} with c < answer length (seeded per row);
- boundary b = prompt_length + c. The virtual row is input_ids[:b + P] (cut at the row end), prompt_length = b,
  and loss_mask is the source mask on [b, b + P), zero elsewhere.

The training pipeline then applies unchanged: the generator's input is pooled at the boundary (last token or the
window mean, `online.summary_pool`), its length input is b, and anchors sit in the loss span. The DFlash drafter
right-pads every microbatch by one block, so no tail tokens are needed; blocks that start in the last 15 positions
of the span have their targets past b + P masked (as at the end of every ordinary row).

Same subsets, row order, primary ids, splits and eval_splits.json as the source; columns cut_p and cut_c are added.
data.json: artifacts (paths, bytes, sha256), token counts and `cache_spec.hidden_states.sequence_length` = 40,960
are rewritten, and a `derived_from` block records the source and the rule. Nothing is pushed.
"""

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
TRAJ = ROOT / "datasets/dyn-spec-qwen3-8b-thinking-v1"
SOURCE, TARGET = "t0001-nemotron-100k", "t0001-cut-v1"
CATEGORIES = ("math", "code", "stem", "chat")
PERIODS = (256, 512, 1024, 2048)
SEED = 20261204
SEQUENCE_LENGTH = 40960


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_periods(keys, seed):
    """{key: P}, equal counts per P (round-robin over a seeded permutation)."""
    order = sorted(keys)
    random.Random(seed).shuffle(order)
    return {key: PERIODS[i % len(PERIODS)] for i, key in enumerate(order)}


def cut(row, period, rng):
    """One virtual row from a source row dict."""
    prompt, ids, mask = row["prompt_length"], row["input_ids"], row["loss_mask"]
    answer = len(ids) - prompt
    if answer < 1:
        raise ValueError(f"{row['primary_id']}: empty answer")
    c = period * rng.randrange(-(-answer // period))  # c in {0, P, ...}, c < answer
    boundary = prompt + c
    end = min(boundary + period, len(ids))
    new_mask = [0] * boundary + list(mask[boundary:end])
    if not any(new_mask):
        raise ValueError(f"{row['primary_id']}: empty loss span at c={c}")
    return {
        **row,
        "input_ids": list(ids[:end]),
        "loss_mask": new_mask,
        "seq_len": end,
        "prompt_length": boundary,
        "cut_p": period,
        "cut_c": c,
    }


def overlap_check(dst, splits, release):
    """NEWMIX-format overlap check (structure_study.Pool.row_ids): no evaluated row shares its primary id, prompt
    tokens or full tokens with any train row of the release. Cut rows are compared on the source prompt
    (input_ids[:prompt_length - cut_c]) and on their own tokens."""
    def keys(row):
        prompt = row["input_ids"][: row["prompt_length"] - row["cut_c"]]
        return {("id", row["primary_id"]),
                ("prompt", hashlib.sha256(str(prompt).encode()).hexdigest()),
                ("full", hashlib.sha256(str(row["input_ids"]).encode()).hexdigest())}
    cols = ["primary_id", "input_ids", "prompt_length", "cut_c"]
    train, files, rows = set(), 0, 0
    for path in sorted(dst.glob("*/*/train.parquet")):
        for row in pq.read_table(path, columns=cols).to_pylist():
            train |= keys(row)
            rows += 1
        files += 1
    evaluated = 0
    overlap = 0
    for name, subset in splits["subsets"].items():
        cat = name.split("-")[0]
        held = {r["primary_id"]: r for r in pq.read_table(dst / cat / name / "validation.parquet",
                                                          columns=cols).to_pylist()}
        for entry in subset["rows"]:
            overlap += bool(keys(held[entry["primary_id"]]) & train)
            evaluated += 1
    return {"train_split_files": files, "train_rows": rows, "evaluated_rows": evaluated, "releases": [release],
            "by": ["primary_id", "prompt token sha256", "full token sha256"], "overlap": overlap,
            "source_check": splits.get("check")}


def write_splits(src, dst, release):
    splits = json.loads((src / "eval_splits.json").read_text())
    splits["release"] = release
    splits["check"] = overlap_check(dst, splits, release)
    if splits["check"]["overlap"]:
        raise ValueError(f"evaluated rows overlap the train rows: {splits['check']}")
    (dst / "eval_splits.json").write_text(json.dumps(splits, indent=1) + "\n")
    print(f"eval_splits.json: {splits['check']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--root", type=Path, default=TRAJ)
    ap.add_argument("--splits-only", action="store_true", help="rewrite eval_splits.json of an existing build")
    args = ap.parse_args()
    src, dst = args.root / "releases" / args.source, args.root / "releases" / args.target
    if args.splits_only:
        write_splits(src, dst, args.target)
        return
    if dst.exists():
        sys.exit(f"{dst} exists; remove it first")
    # Pass 1: P per row, separately for train and held-out (keys: (membership, primary_id)).
    keys = {"train": [], "held": []}
    for cat in CATEGORIES:
        for path in sorted((src / cat).glob(f"{cat}-*/*.parquet")):
            table = pq.read_table(path, columns=["primary_id"])
            group = "train" if path.stem == "train" else "held"
            keys[group] += table.column("primary_id").to_pylist()
    periods = {}
    for group, ids in keys.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate primary ids in {group}")
        periods.update({(group, k): p for k, p in assign_periods(ids, SEED + (group == "held")).items()})
    # Pass 2: write.
    stats = {"rows": 0, "tokens": 0, "supervised": 0, "per_period": {str(p): 0 for p in PERIODS}}
    for cat in CATEGORIES:
        record = json.loads((src / cat / "data.json").read_text())
        manifest = record["manifest"]
        artifacts, tokens, supervised = [], 0, 0
        for ref in record["artifacts"]:
            rel = Path(ref["path"]).relative_to(f"releases/{args.source}")
            group = "train" if rel.stem == "train" else "held"
            table = pq.read_table(src / rel)
            rows = []
            for row in table.to_pylist():
                rng = random.Random(f"{SEED}:{row['primary_id']}")
                period = periods[(group, row["primary_id"])]
                rows.append(cut(row, period, rng))
                stats["per_period"][str(period)] += 1
            schema = table.schema.append(pa.field("cut_p", pa.int64())).append(pa.field("cut_c", pa.int64()))
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), out)
            artifacts.append({**ref, "path": f"releases/{args.target}/{rel}", "bytes": out.stat().st_size,
                              "sha256": sha256(out)})
            tokens += sum(r["seq_len"] for r in rows)
            supervised += sum(sum(r["loss_mask"]) for r in rows)
            stats["rows"] += len(rows)
        manifest = copy.deepcopy(manifest)
        manifest["cache_spec"]["hidden_states"]["sequence_length"] = SEQUENCE_LENGTH
        manifest["tokens"], manifest["supervised_tokens"] = tokens, supervised
        rule = {"periods": list(PERIODS), "seed": SEED, "equal_rows_per_period": True,
                "c": "uniform over multiples of P below the answer length", "loss": "[prompt + c, prompt + c + P)"}
        manifest["prepared_fingerprint"] = hashlib.sha256(
            json.dumps([manifest["prepared_fingerprint"], rule], sort_keys=True).encode()).hexdigest()
        record = {**record, "manifest": manifest, "artifacts": artifacts,
                  "derived_from": {"release": args.source, "script": "scripts/dflash_port/lhtrain/build_cut_release.py",
                                   "rule": rule}}
        (dst / cat / "data.json").write_text(json.dumps(record, indent=1) + "\n")
        stats["tokens"] += tokens
        stats["supervised"] += supervised
        print(f"{cat}: {len(artifacts)} files, {tokens:,} tokens, {supervised:,} supervised", flush=True)
    write_splits(src, dst, args.target)
    (dst / "release_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
