#!/usr/bin/env bash
# Thinking-mode generation for t0001-nemotron-100k (build_think_release.py generate): one Qwen3-8B vLLM server per
# GPU, shard g of 8 on GPU g. Rows are generated in selection order (validation, test, OOD v4, then train), so the
# evaluation sets finish first. Resumable: a rerun skips rows already in responses/. Each GPU retries up to 4 times
# (fresh server) if its client exits non-zero (failed rows or a dead server). Then stats.
# --max-num-seqs 56: with 512 the KV cache (~375K tokens/GPU) overflowed as answers grew, ~70 preemptions/min/GPU
# (recompute) and throughput fell to ~1.7K tok/s/GPU (2026-12-03 16:10). 56 x ~5K tokens in flight fits.
#   setsid nohup scripts/dflash_port/thinkdata/generate.sh > LOG 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
work=output/dflash-lora/thinkdata/t0001-nemotron-100k
logs=$work/logs/gen_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$logs"
shard() {
  local g=$1 port=$((8100 + $1))
  local prov="$work/provenance/gpu$g/vllm"; mkdir -p "$prov"
  for attempt in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$g .venv-vllm/bin/python scripts/launch_vllm.py responses models/qwen3-8b \
      --strict-provenance --provenance-dir "$prov" \
      -- --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port $port \
      --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.90 --max-num-seqs 56 \
      --generation-config vllm > "$logs/server$g-a$attempt.log" 2>&1 &
    local server=$! ready=1 deadline=$((SECONDS + 2400))
    until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do
      kill -0 $server 2>/dev/null || { echo "gpu$g server exited (attempt $attempt)"; ready=0; break; }
      (( SECONDS < deadline )) || { echo "gpu$g server not ready"; ready=0; break; }
      sleep 5
    done
    if (( ready )); then
      echo "[$(date -u +%T)] gpu$g ready (attempt $attempt)"
      .venv/bin/python scripts/dflash_port/thinkdata/build_think_release.py generate --shard $g/8 \
        --endpoint "http://127.0.0.1:$port/v1" --workers 96 >> "$logs/client$g.log" 2>&1
      local rc=$?
      echo "[$(date -u +%T)] gpu$g client exit=$rc (attempt $attempt)"
    else
      local rc=1
    fi
    kill $server 2>/dev/null; wait $server 2>/dev/null
    (( rc == 0 )) && return 0
    sleep 30
  done
  return 1
}
for g in 0 1 2 3 4 5 6 7; do shard $g & done
wait
.venv/bin/python scripts/dflash_port/thinkdata/build_think_release.py stats > "$logs/stats.log" 2>&1
echo "[$(date -u +%T)] stats exit=$?"
echo "[$(date -u +%T)] THINKDATA GEN DONE"
