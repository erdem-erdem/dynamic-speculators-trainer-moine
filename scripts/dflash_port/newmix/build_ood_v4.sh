#!/usr/bin/env bash
# OOD v4 answers (user 2026-11-20): build_ood_v4.py select first, then
#   scripts/dflash_port/newmix/build_ood_v4.sh GPU PORT
# Starts the target with `launch_vllm.py responses --strict-provenance` (provenance in
# output/dflash-lora/ood-v4.provenance/vllm), generates and writes output/dflash-lora/ood-v4, stops the server.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
gpu="${1:?gpu}"; port="${2:?port}"
out=output/dflash-lora/ood-v4
provenance="$out.provenance/vllm"
mkdir -p "$provenance" output/dflash-lora/logs
log="output/dflash-lora/logs/ood-v4-responses-$(date -u +%Y%m%dT%H%M%SZ).log"
CUDA_VISIBLE_DEVICES="$gpu" .venv-vllm/bin/python scripts/launch_vllm.py responses models/qwen3-8b \
  --strict-provenance --provenance-dir "$provenance" \
  -- --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port "$port" \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 256 \
  --generation-config vllm > "$log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 1800))
until curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; do
  kill -0 "$server" 2>/dev/null || { tail -40 "$log" >&2; echo "server exited" >&2; exit 1; }
  (( SECONDS < deadline )) || { echo "server not ready in 30 min" >&2; exit 1; }
  sleep 5
done
echo "server ready"
.venv/bin/python scripts/dflash_port/newmix/build_ood_v4.py build --out "$out" \
  --endpoint "http://127.0.0.1:${port}/v1" --provenance-dir "$provenance"
echo "OOD V4 DONE"
