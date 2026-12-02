#!/usr/bin/env bash
# Thinking-mode answers for one or more prompt sets (think_gen.py select-*), one Qwen3-8B vLLM server per GPU,
# shard i of every set on GPU i, sets in the given order on the same servers. Provenance per set and GPU.
#   setsid nohup scripts/dflash_port/longhorizon/think_gen.sh DIR [DIR ...] > LOG 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
dirs=("$@")
logs=output/dflash-lora/longhorizon/logs/think_gen_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$logs"
shard() {
  local g=$1 port=$((8100 + $1))
  local prov="${dirs[0]}/provenance/gpu$g/vllm"; mkdir -p "$prov"
  CUDA_VISIBLE_DEVICES=$g .venv-vllm/bin/python scripts/launch_vllm.py responses models/qwen3-8b \
    --strict-provenance --provenance-dir "$prov" \
    -- --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port $port \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.90 --max-num-seqs 512 \
    --generation-config vllm > "$logs/server$g.log" 2>&1 &
  local server=$!
  local deadline=$((SECONDS + 2400))
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do
    kill -0 $server 2>/dev/null || { echo "gpu$g server exited"; return 1; }
    (( SECONDS < deadline )) || { echo "gpu$g server not ready"; kill $server; return 1; }
    sleep 5
  done
  echo "[$(date -u +%T)] gpu$g ready"
  for d in "${dirs[@]}"; do
    [ "$d" = "${dirs[0]}" ] || { mkdir -p "$d/provenance/gpu$g"; cp -r "$prov" "$d/provenance/gpu$g/"; }
    .venv/bin/python scripts/dflash_port/longhorizon/think_gen.py generate --out "$d" --shard $g --nshards 8 \
      --endpoint "http://127.0.0.1:$port/v1" > "$logs/client$g-$(basename "$d").log" 2>&1
    echo "[$(date -u +%T)] gpu$g $(basename "$d") exit=$?"
  done
  kill $server; wait $server 2>/dev/null
}
for g in 0 1 2 3 4 5 6 7; do shard $g & done
wait
for d in "${dirs[@]}"; do
  .venv/bin/python scripts/dflash_port/longhorizon/think_gen.py analyze --out "$d" > "$d/analyze.log" 2>&1
  echo "[$(date -u +%T)] analyze $(basename "$d") exit=$?"
done
echo "[$(date -u +%T)] THINK_GEN DONE"
