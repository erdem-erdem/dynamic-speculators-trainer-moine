"""Run the authors' bs = 1 protocol (baseline vs tts_s1) on Qwen3-8B + z-lab DFlash over a pool of GPUs (TTSCMP P3).

One job = one (arm, benchmark) = one `run_live.py` process = one SGLang server on one GPU, with that arm's accept log
directory. Jobs are restartable (run_bs1 skips recorded requests). Provenance is written once to <out>/provenance.json.

    python scripts/dflash_port/ttscmp/live/drive.py --gpus 1,2,3,4,5,6,7 [--benchmarks ...] [--num-prompts 32]
    python scripts/dflash_port/ttscmp/live/drive.py --gpus 1 --benchmarks aime2025 --num-prompts 2 \
        --max-new-tokens 4096 --out output/dflash-lora/ttscmp/live/smoke          # smoke
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXT = Path("/workspace/yusuf/dyn-spec/external/tts")
PY = EXT / "venv/bin/python"
TARGET = ROOT / "models/qwen3-8b"
DRAFT = EXT / "models/z-lab-Qwen3-8B-DFlash-b16"
# Longest first (AIME, LCB and OlympiadBench run to 32K most often).
BENCHMARKS = ["aime2024", "aime2025", "lcb_hard", "olympiadbench_math", "olympiadbench_physics", "gpqa_diamond",
              "theoremqa", "math500_hard"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(out, args):
    dst = out / "provenance.json"
    if dst.exists():
        return
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "ours_git_sha": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(),
        "tts_repo_sha": (EXT / "logs/repo_sha.txt").read_text().strip(),
        "tts_build_src_diff": (EXT / "logs/build_src_pyproject.diff").read_text(),
        "venv_notes": "sglang from build_src (Rust gRPC extension dropped); kernels==0.12.3 (0.19.1 breaks "
                      "transformers 5.6 import)",
        "target": str(TARGET), "draft": str(DRAFT),
        "draft_sha256": sha256(DRAFT / "model.safetensors"),
        "target_sha256": {p.name: sha256(p) for p in sorted(TARGET.glob("*.safetensors"))},
        "argv": sys.argv,
        "args": vars(args),
    }
    out.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rec, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--arms", default="baseline,tts_s1")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--prompts", default=str(ROOT / "output/dflash-lora/ttscmp/live/prompts"))
    ap.add_argument("--out", default=str(ROOT / "output/dflash-lora/ttscmp/live/runs"))
    ap.add_argument("--port-base", type=int, default=31310)
    # run_bs1 sets --mem-fraction-static 0.75 for DFlash; on an 80 GB GPU that leaves ~5 GB, and the full-weight TTS
    # state (fp32 masters + Adam + grads of the 1.05B-parameter drafter, ~17 GB) runs out of memory (smoke 2026-12-05).
    # 0.55 still leaves a KV pool far above 32K tokens; the same value for both arms.
    ap.add_argument("--mem-fraction", type=float, default=0.55)
    args = ap.parse_args()
    out = Path(args.out).resolve()  # the server runs with cwd = their repository
    provenance(out, args)
    gpus = [int(g) for g in args.gpus.split(",")]
    jobs = [(arm, b) for b in args.benchmarks.split(",") for arm in args.arms.split(",")
            if (Path(args.prompts) / f"{b}__qwen3-8b.json").exists()]
    missing = [b for b in args.benchmarks.split(",") if not (Path(args.prompts) / f"{b}__qwen3-8b.json").exists()]
    if missing:
        print(f"no prompts for {missing}: skipped", flush=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    running = {}  # gpu -> (proc, job)
    t0 = time.time()
    while jobs or running:
        for g in gpus:
            if g in running and running[g][0].poll() is not None:
                proc, job = running.pop(g)
                print(f"[{time.time() - t0:7.0f}s] GPU {g}: {job} exit {proc.returncode}", flush=True)
            if g not in running and jobs:
                arm, b = jobs.pop(0)
                cmd = [str(PY), str(Path(__file__).with_name("run_live.py")), "--model", "qwen3-8b",
                       "--target", str(TARGET), "--draft", str(DRAFT), "--gpus", str(g),
                       "--port", str(args.port_base + g), "--arms", arm, "--benchmarks", b,
                       "--num-prompts", str(args.num_prompts), "--max-new-tokens", str(args.max_new_tokens),
                       "--prompts-dir", str(Path(args.prompts).resolve()), "--mem-fraction", f"{args.mem_fraction:g}", "--out-dir", str(out),
                       f"--extra-server-args=--speculative-accept-log-dir {out / 'accept' / arm}"]
                log = open(out / "logs" / f"{b}__{arm}.log", "a")
                running[g] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), (arm, b))
                print(f"[{time.time() - t0:7.0f}s] GPU {g}: start {arm} {b}", flush=True)
        time.sleep(10)
    print(f"LIVE DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
