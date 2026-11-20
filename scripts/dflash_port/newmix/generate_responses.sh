#!/usr/bin/env bash
# NEWMIX responses for one shard of a release selection (build_release.py select first).
#   scripts/dflash_port/newmix/generate_responses.sh RELEASE DECODING GPU PORT SHARD   (SHARD: i/n)
# Starts the target with `launch_vllm.py responses --strict-provenance` (provenance in
# output/dflash-lora/newmix/release-work/RELEASE/provenance-<i>of<n>/vllm), generates the shard
# (resumable: finished 2,000-row chunks are kept), always stops the server.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
release="${1:?release}"; decoding="${2:?decoding}"; gpu="${3:?gpu}"; port="${4:?port}"; shard="${5:?shard i/n}"
work="output/dflash-lora/newmix/release-work/$release"
provenance="$work/provenance-${shard/\//of}/vllm"
mkdir -p "$provenance" output/dflash-lora/logs
log="output/dflash-lora/logs/responses-$release-${shard/\//of}-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "server: release=$release decoding=$decoding gpu=$gpu port=$port shard=$shard log=$log"
CUDA_VISIBLE_DEVICES="$gpu" .venv-vllm/bin/python scripts/launch_vllm.py responses models/qwen3-8b \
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
.venv/bin/python scripts/dflash_port/newmix/build_release.py generate --release "$release" \
  --decoding "$decoding" --shard "$shard" --endpoint "http://127.0.0.1:${port}/v1" --workers 256
