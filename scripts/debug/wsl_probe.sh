#!/usr/bin/env bash
set -u
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
BIN=/root/llama.cpp/build/bin
MODEL=${ROOT}/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf
echo "bin ls:"; ls "$BIN" | grep -E '^llama' | tr '\n' ' '; echo
"$BIN/llama-cli" -m "$MODEL" -p "The capital of France is" -n 16 --no-warmup --temp 0 > /tmp/o.txt 2> /tmp/e.txt
echo "rc=$?"
wc -c /tmp/o.txt /tmp/e.txt
echo "--- stdout"; cat /tmp/o.txt | head -20
echo "--- stderr"; head -40 /tmp/e.txt
