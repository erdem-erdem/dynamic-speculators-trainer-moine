"""The authors' batch-size-1 benchmark (`experiments/tts/run_bs1.py`), unchanged, plus the answers (TTSCMP P3).

Runs their `run_bs1.main()` from the build copy of their repository (`external/tts/build_src`, = commit bee77c8 except
the dropped Rust gRPC extension). The only change is `generate`: the same request and the same record, and in
addition the answer's token ids (`output_ids` of the response) and the prompt's token ids (the prompt text tokenized
with the target's tokenizer; checked against the server's `prompt_tokens`) are appended to
`<run_dir>/outputs/<benchmark>__<arm>.jsonl`. Our harness re-walks these answers (V6, V7).

    run_live.py --model qwen3-8b --target models/qwen3-8b --draft external/tts/models/z-lab-Qwen3-8B-DFlash-b16 \
        --gpus 1 --port 31311 --arms baseline --benchmarks aime2025 \
        --prompts-dir output/dflash-lora/ttscmp/live/prompts --out-dir output/dflash-lora/ttscmp/live/runs \
        --extra-server-args="--speculative-accept-log-dir output/dflash-lora/ttscmp/live/runs/accept/baseline"

Every argument is run_bs1's. Run with the authors' venv (`external/tts/venv/bin/python`).
"""

import json
import os
import sys
import time

BUILD = "/workspace/yusuf/dyn-spec/external/tts/build_src/experiments/tts"
sys.path.insert(0, BUILD)

import run_bs1 as R  # noqa: E402  (the authors' module)

_TOKENIZERS = {}


def _tokenizer(path):
    if path not in _TOKENIZERS:
        from transformers import AutoTokenizer  # noqa: PLC0415

        _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path)
    return _TOKENIZERS[path]


def generate(args, text, rid, max_new_tokens):
    """`run_bs1.generate`, verbatim, plus the answer ids."""
    t0 = time.time()
    out = R.http_json(
        f"http://127.0.0.1:{args.port}/generate",
        {"text": text, "rid": rid,
         "sampling_params": {"temperature": 0.0,
                             "max_new_tokens": max_new_tokens}},
        timeout=6 * 3600)
    latency = time.time() - t0
    mi = out["meta_info"]
    comp, verify_ct = mi["completion_tokens"], mi.get("spec_verify_ct")
    rec = {
        "completion_tokens": comp,
        "spec_verify_ct": verify_ct,
        "al": round(comp / verify_ct, 4) if verify_ct else None,
        "latency_s": round(latency, 2),
        "tok_s": round(comp / latency, 2),
        "finish_reason": (mi.get("finish_reason") or {}).get("type"),
    }
    # --- TTSCMP addition: keep the answer for the harness re-walk.
    if not rid.startswith("warmup-"):
        arm, bench = rid.split("-")[0], rid.split("-")[1]
        prompt_ids = _tokenizer(args.target)(text, add_special_tokens=False)["input_ids"]
        dst = os.path.join(args.run_dir, "outputs", f"{bench}__{arm}.jsonl")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "a") as f:
            f.write(json.dumps({"rid": rid, "prompt_ids": prompt_ids, "prompt_tokens": mi.get("prompt_tokens"),
                                "prompt_ids_match": len(prompt_ids) == mi.get("prompt_tokens"),
                                "output_ids": out.get("output_ids"), **rec}) + "\n")
    return rec


R.generate = generate

if __name__ == "__main__":
    R.main()
