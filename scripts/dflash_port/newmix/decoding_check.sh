#!/usr/bin/env bash
# NEWMIX decoding check (user 2026-11-20): greedy vs r0001 sampling on the same 1,000 prompts.
#   scripts/dflash_port/newmix/decoding_check.sh MODE GPU PORT     (MODE: greedy | sample)
# Starts the target with `launch_vllm.py responses --strict-provenance` (provenance in
# <out>/provenance-MODE/vllm), runs decoding_check.py generate, always stops the server.
# Prompts must exist (decoding_check.py select); analysis: decoding_check.py analyze.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
mode="${1:?mode}"; gpu="${2:?gpu}"; port="${3:?port}"
out=output/dflash-lora/newmix/decoding-check
target=models/qwen3-8b
provenance="$out/provenance-$mode/vllm"
mkdir -p "$provenance" output/dflash-lora/logs
log="output/dflash-lora/logs/decoding-$mode-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "server: mode=$mode gpu=$gpu port=$port log=$log"
CUDA_VISIBLE_DEVICES="$gpu" .venv-vllm/bin/python scripts/launch_vllm.py responses "$target" \
  --strict-provenance --provenance-dir "$provenance" \
  -- --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port "$port" \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 256 \
  --generation-config vllm \
  > "$log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 1800))
until curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; do
  kill -0 "$server" 2>/dev/null || { tail -40 "$log" >&2; echo "server exited" >&2; exit 1; }
  (( SECONDS < deadline )) || { tail -40 "$log" >&2; echo "server not ready in 30 min" >&2; exit 1; }
  sleep 5
done
echo "server ready"
.venv/bin/python scripts/dflash_port/newmix/decoding_check.py generate --out "$out" --mode "$mode" \
  --endpoint "http://127.0.0.1:${port}/v1" --workers 256
echo "DONE $mode"
