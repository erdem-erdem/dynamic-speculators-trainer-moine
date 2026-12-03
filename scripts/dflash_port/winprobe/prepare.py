"""WINPROBE stage 0 (2026-12-03): select rows (800 probe, rest for SAE training), build windows, check text spans.

    python scripts/dflash_port/winprobe/prepare.py

Writes output/dflash-lora/winprobe/{rows.parquet, windows.parquet, prepare.json}. The text check rebuilds each
probe row's text from per-token bytes (common.text_with_offsets) and compares it with tokenizer.decode.
"""

import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import common as C


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    df = C.load_pilot()
    probe, train = C.select_rows(df)
    probe["split"], train["split"] = "probe", "train"
    rows = pd.concat([probe, train], ignore_index=True)
    rows["answer_len"] = rows.token_ids.map(len)
    rows["think_end"] = rows.token_ids.map(lambda a: C.think_end(a) or -1)
    rows.to_parquet(C.OUT / "rows.parquet", index=False)
    w = C.window_table(probe)
    w.to_parquet(C.OUT / "windows.parquet", index=False)

    tok = AutoTokenizer.from_pretrained(C.TARGET)
    tb = C.byte_level_decoder(tok)
    mism, checked = [], 0
    for r in probe.itertuples(index=False):
        ids = list(map(int, r.prompt_token_ids)) + list(map(int, r.token_ids))
        text, off = C.text_with_offsets(ids, tb)
        ref = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        checked += 1
        if text != ref:
            mism.append(r.id)
    info = {
        "pilot_rows": len(df), "dedup_dropped": len(df) - len(rows), "probe": len(probe), "train": len(train),
        "probe_per_cat": probe.category.value_counts().to_dict(),
        "train_answer_tokens": int(train.token_ids.map(len).sum()),
        "probe_answer_len_median": probe.groupby("category").token_ids.apply(lambda s: int(np.median(s.map(len)))).to_dict(),
        "probe_no_think": int((rows[rows.split == "probe"].think_end < 0).sum()),
        "windows": len(w),
        "windows_per_key": w.groupby("key").size().to_dict(),
        "short_share": w.groupby(["key"]).short.mean().round(3).to_dict(),
        "text_check": {"rows": checked, "mismatch": len(mism), "ids": mism[:10]},
    }
    (C.OUT / "prepare.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
