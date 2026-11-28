"""Full trajectory release `n0002-full`: every train row of the 6-domain dataset (user 2026-11-28).

Extends `newmix/build_release.py` (release n0001-102k) from the first 17 x 1,000 train rows per category to ALL train
rows (1,195,092), in the same order (dataset `sample_order`, formal round-robin over SQL / Lean / TikZ), the same
decoding (`sample`: T 0.7, top-p 0.8, top-k 20, seed 0; thinking off; cap min(4096, 8192 - prompt)) and the same
trajectory format.

    build_full_release.py select              selection.parquet (+ checks against n0001, disjointness)
    build_full_release.py seed                copy the n0001 responses (by row id) into this release's response dir
    newmix/generate_responses.sh n0002-full sample GPU PORT i/n      (unchanged; reads this selection)
    build_full_release.py package             parquet + data.json under datasets/.../releases/n0002-full

Membership:
- subset k of a category = train rows [k*1000, (k+1)*1000) in that order; the last subset is partial;
- subsets 0..16: identical to n0001 (train rows AND their 50 held-out rows), checked row by row in `select`, so the
  NEWMIX evaluation rows (eval_splits.json) and all 107,100 n0001 responses carry over;
- subsets >= 17 have no held-out rows (validation / test come only from subsets 0..16, as in NEWMIX).
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "newmix"))
import build_release as br  # noqa: E402

RELEASE = os.environ.get("AMB_FULL_RELEASE", "n0002-full")  # n0002-pkgtest: package/loader test
SOURCE = "n0001-102k"


def order_all(d):
    """All rows of d in release order; formal: round-robin over sub-domains, skipping exhausted ones (the first
    17,000 rows equal br.interleave's)."""
    if d.domain.iloc[0] != "formal_structured":
        return d
    queues = [list(g.index) for _, g in sorted(d.groupby("sub_domain"))]
    out, pos = [], [0] * len(queues)
    while len(out) < len(d):
        for qi, q in enumerate(queues):
            if pos[qi] < len(q):
                out.append(q[pos[qi]])
                pos[qi] += 1
    return d.loc[out]


def select(_args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(br.TOKENIZER)
    cols = ["id", "domain", "sub_domain", "messages", "sample_order", "task_type", "license", "source_dataset"]
    splits = {s: pd.read_parquet(br.DATA / f"{s}.parquet", columns=cols) for s in ("train", "validation", "test")}
    # Disjointness of the train split from the held-out splits: id and prompt text.
    held_text = {json.dumps(list(m), default=str) for s in ("validation", "test") for m in splits[s].messages}
    held_ids = set(splits["validation"].id) | set(splits["test"].id)
    assert not (set(splits["train"].id) & held_ids), "train/held-out ids overlap"
    overlap = sum(json.dumps(list(m), default=str) in held_text for m in splits["train"].messages)
    print(f"train rows whose messages equal a held-out row: {overlap}", flush=True)
    assert overlap == 0
    rows, subsets = [], {}
    for c_i, (dom, cat) in enumerate(br.CATEGORIES.items()):
        tr = order_all(splits["train"][splits["train"].domain == dom].sort_values("sample_order"))
        assert tr.index.is_unique
        head = br.interleave(splits["train"][splits["train"].domain == dom].sort_values("sample_order"),
                             br.SUBSETS * br.TRAIN_PER_SUBSET)
        assert list(tr.index[: len(head)]) == list(head.index), f"{cat}: prefix differs from n0001 order"
        holds = {s: br.stratified(splits[s][splits[s].domain == dom], br.SEED + c_i) for s in ("validation", "test")}
        held = {}
        for src, order in (("test", br.TEST_SUBSETS), ("validation", br.VAL_ORDER)):
            for j, k in enumerate(order):
                held[k] = holds[src].iloc[j * br.VAL_PER_SUBSET:(j + 1) * br.VAL_PER_SUBSET]
        n_sub = math.ceil(len(tr) / br.TRAIN_PER_SUBSET)
        subsets[cat] = n_sub
        for k in range(n_sub):
            part = tr.iloc[k * br.TRAIN_PER_SUBSET:(k + 1) * br.TRAIN_PER_SUBSET]
            frames = [("train", part, "train")]
            if k < br.SUBSETS:
                frames.append(("validation", held[k], "test" if k in br.TEST_SUBSETS else "validation"))
            for membership, frame, source_split in frames:
                for r in frame.itertuples(index=False):
                    rows.append({"id": r.id, "category": cat, "subset_id": f"{cat}-{k:05d}", "membership": membership,
                                 "source_split": source_split, "domain": r.domain, "sub_domain": r.sub_domain,
                                 "task_type": r.task_type, "license": r.license, "source_dataset": r.source_dataset,
                                 "messages": [{"role": m["role"], "content": m["content"]} for m in r.messages]})
    df = pd.DataFrame(rows)
    assert df.id.is_unique
    print(f"{len(df)} rows; tokenizing", flush=True)
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in df.messages]
    df["prompt_token_ids"] = tok(texts, add_special_tokens=False)["input_ids"]
    df["prompt_length"] = df.prompt_token_ids.map(len)
    df["max_tokens"] = (br.CONTEXT - df.prompt_length).clip(upper=br.MAX_TOKENS)
    assert (df.max_tokens > 0).all()
    df["primary_id"] = [br.sha(f"{br.DATASET_REPO}@{br.DATASET_REV}/{i}") for i in df.id]
    df["row"] = range(len(df))
    # Row-by-row identity with n0001 for subsets 0..16 (membership, prompt tokens, cap).
    old = pd.read_parquet(br.WORK / SOURCE / "selection.parquet",
                          columns=["id", "subset_id", "membership", "prompt_token_ids", "max_tokens"])
    new = df[df.id.isin(set(old.id))].set_index("id").loc[old.id]
    assert len(new) == len(old), "n0001 rows missing from the full selection"
    assert (new.subset_id.values == old.subset_id.values).all()
    assert (new.membership.values == old.membership.values).all()
    assert (new.max_tokens.values == old.max_tokens.values).all()
    assert all(list(a) == list(b) for a, b in zip(new.prompt_token_ids, old.prompt_token_ids)), "prompt tokens differ"
    print(f"n0001 rows identical: {len(old)}", flush=True)
    out = br.WORK / RELEASE
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "selection.parquet", index=False)
    subsets["_train_rows"] = int((df.membership == "train").sum())
    (out / "subsets.json").write_text(json.dumps(subsets, indent=1))
    print(df.groupby(["category", "membership"]).size().unstack().to_string())
    print(json.dumps(subsets))


def seed(_args):
    """n0001 responses (all 107,100, keyed by id) as one chunk of this release; generate skips them."""
    out = br.WORK / RELEASE
    rdir = out / "responses-sample"
    rdir.mkdir(parents=True, exist_ok=True)
    target = rdir / f"seed-{SOURCE}.jsonl"
    if target.exists():
        print(f"exists: {target}")
        return
    resp = br.load_responses(br.WORK / SOURCE, "sample")
    sel = set(pd.read_parquet(out / "selection.parquet", columns=["id"]).id)
    # n0001's response dir also holds answers to its first held-out draw (selection_v1), no longer selected.
    n1 = set(pd.read_parquet(br.WORK / SOURCE / "selection.parquet", columns=["id"]).id)
    assert n1 <= set(resp), "n0001 rows without a response"
    resp = {i: r for i, r in resp.items() if i in n1}
    assert set(resp) <= sel, "n0001 responses outside the full selection"
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps({**r, "id": i}) + "\n" for i, r in resp.items()))
    tmp.rename(target)
    print(f"seeded {len(resp)} responses -> {target}")


def package(args):
    """br.package with this release's per-category subset counts and partial / held-out-free subsets."""
    subsets = json.loads((br.WORK / RELEASE / "subsets.json").read_text())
    subsets.pop("_train_rows")
    original_subsets = br.SUBSETS
    orig_categories = br.CATEGORIES
    sel = pd.read_parquet(br.WORK / RELEASE / "selection.parquet", columns=["category", "subset_id", "membership"])
    counts = sel.groupby(["subset_id", "membership"]).size().to_dict()
    for (sid, membership), n in counts.items():
        k = int(sid.rsplit("-", 1)[1])
        cat = sid.rsplit("-", 1)[0]
        if membership == "validation":
            assert k < original_subsets and n == br.VAL_PER_SUBSET, (sid, n)
            continue
        else:
            assert n == br.TRAIN_PER_SUBSET or k == subsets[cat] - 1, (sid, n)
    # The loader requires 1,000 train + 50 held-out rows per subset unless a subset declares its own counts.
    irregular = {}
    for sid in sel.subset_id.unique():
        n_train, n_val = counts.get((sid, "train"), 0), counts.get((sid, "validation"), 0)
        if (n_train, n_val) != (br.TRAIN_PER_SUBSET, br.VAL_PER_SUBSET):
            irregular[sid] = {"train": int(n_train), "validation": int(n_val)}
    # br.package loops over range(SUBSETS) for every category: run it once per category with that category's count.
    stats = {}
    # br.package reloads every response per call; load the 1.2M once and hand the same dict to each category.
    original_load = br.load_responses
    cached = original_load(br.WORK / RELEASE, "sample")
    br.load_responses = lambda _out, _decoding: cached
    try:
        for dom, cat in orig_categories.items():
            br.CATEGORIES = {dom: cat}
            br.SUBSETS = subsets[cat]
            br.package(argparse.Namespace(release=RELEASE, decoding="sample"))
            stats.update(json.loads((br.TRAJ_ROOT / "releases" / RELEASE / "release_stats.json").read_text()))
            stats.pop("_length_capped")
    finally:
        br.CATEGORIES, br.SUBSETS = orig_categories, original_subsets
        br.load_responses = original_load
    for cat in orig_categories.values():
        path = br.TRAJ_ROOT / "releases" / RELEASE / cat / "data.json"
        record = json.loads(path.read_text())
        for subset in record["manifest"]["subsets"]:
            if subset["id"] in irregular:
                subset["expected_counts"] = irregular[subset["id"]]
        path.write_text(json.dumps(record, indent=1))
    print(f"irregular subsets declared: {len(irregular)}")
    resp = cached
    ids = pd.read_parquet(br.WORK / RELEASE / "selection.parquet", columns=["id"]).id
    stats["_length_capped"] = int(sum(resp[i]["finish_reason"] == "length" for i in ids))
    (br.TRAJ_ROOT / "releases" / RELEASE / "release_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def pkgtest(_args):
    """Test release n0002-pkgtest from n0002-full's selection, n0001 rows only (they have responses), with the full
    release's structural cases: subset 16 of every category keeps 500 train rows and no held-out rows (partial last
    subset, no validation)."""
    src, out = br.WORK / "n0002-full", br.WORK / "n0002-pkgtest"
    sel = pd.read_parquet(src / "selection.parquet")
    n1 = set(pd.read_parquet(br.WORK / SOURCE / "selection.parquet", columns=["id"]).id)
    sel = sel[sel.id.isin(n1)]
    last = sel.subset_id.str.endswith("-00016")
    drop = last & ((sel.membership == "validation") | (sel.groupby("subset_id").cumcount() >= 500))
    sel = sel[~drop].copy()
    sel["row"] = range(len(sel))
    out.mkdir(parents=True, exist_ok=True)
    (out / "responses-sample").mkdir(exist_ok=True)
    sel.to_parquet(out / "selection.parquet", index=False)
    subsets = {c: 17 for c in br.CATEGORIES.values()}
    subsets["_train_rows"] = int((sel.membership == "train").sum())
    (out / "subsets.json").write_text(json.dumps(subsets, indent=1))
    shutil.copy(src / "responses-sample" / f"seed-{SOURCE}.jsonl", out / "responses-sample" / f"seed-{SOURCE}.jsonl")
    print(sel.groupby(["category", "membership"]).size().unstack().to_string(), subsets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "seed", "package", "pkgtest"])
    args = ap.parse_args()
    {"select": select, "seed": seed, "package": package, "pkgtest": pkgtest}[args.cmd](args)


if __name__ == "__main__":
    main()
