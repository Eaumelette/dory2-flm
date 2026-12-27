#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Start the llama.cpp PR #32766 reference server inside WSL, background, port 8081.
set -u
BIN=/root/llama.cpp/build/bin
MODEL=${ROOT}/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf
pkill -f 'llama-server.*8081' 2>/dev/null || true
sleep 1
nohup "$BIN/llama-server" -m "$MODEL" --port 8081 -c 4096 -t 12 --no-webui > /tmp/llama_srv.log 2>&1 &
echo "pid=$!"
for i in $(seq 1 60); do
  if curl -s -o /dev/null "http://127.0.0.1:8081/health"; then echo "up after ${i}s"; break; fi
  sleep 1
done
tail -6 /tmp/llama_srv.log
