#!/usr/bin/env bash
# Long-horizon pilot (2026-12-02): one Qwen3-8B vLLM server per GPU (thinking-mode lengths need max-model-len 40,960),
# shard i of the 2,400 prompts on GPU i. Provenance per server. Prompts must exist (think_pilot.py select).
#   setsid nohup scripts/dflash_port/longhorizon/think_pilot.sh > output/dflash-lora/longhorizon/pilot/run.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
out=output/dflash-lora/longhorizon/pilot
mkdir -p "$out/logs"
shard() {
  local g=$1 port=$((8100 + $1))
  local prov="$out/provenance/gpu$g/vllm"; mkdir -p "$prov"
  CUDA_VISIBLE_DEVICES=$g .venv-vllm/bin/python scripts/launch_vllm.py responses models/qwen3-8b \
    --strict-provenance --provenance-dir "$prov" \
    -- --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port $port \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.90 --max-num-seqs 512 \
    --generation-config vllm > "$out/logs/server$g.log" 2>&1 &
  local server=$!
  local deadline=$((SECONDS + 1800))
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do
    kill -0 $server 2>/dev/null || { echo "gpu$g server exited"; return 1; }
    (( SECONDS < deadline )) || { echo "gpu$g server not ready"; kill $server; return 1; }
    sleep 5
  done
  echo "[$(date -u +%T)] gpu$g ready"
  .venv/bin/python scripts/dflash_port/longhorizon/think_pilot.py generate --out "$out" --shard $g --nshards 8 \
    --endpoint "http://127.0.0.1:$port/v1" > "$out/logs/client$g.log" 2>&1
  echo "[$(date -u +%T)] gpu$g client exit=$?"
  kill $server; wait $server 2>/dev/null
}
for g in 0 1 2 3 4 5 6 7; do shard $g & done
wait
.venv/bin/python scripts/dflash_port/longhorizon/think_pilot.py analyze --out "$out"
echo "[$(date -u +%T)] PILOT DONE"
