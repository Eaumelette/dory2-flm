#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
# Smoke test of the llama.cpp PR #32766 reference build inside WSL (Ubuntu 24.04).
set -u
BIN=/root/llama.cpp/build/bin
MODEL=${ROOT}/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf

"$BIN/llama-cli" --help 2>&1 | grep -iE 'single|conversation|no-cnv|prompt|simple|logits|--temp' | head -16
echo "=== run ==="
"$BIN/llama-cli" -m "$MODEL" -p "The capital of France is" -n 16 --no-warmup --temp 0 2>&1 | tail -25
echo "rc=${PIPESTATUS[0]}"
