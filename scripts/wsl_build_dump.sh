#!/usr/bin/env bash
set -euo pipefail
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SRC=${ROOT}/scripts/llama_dump_layers.cpp
cd /root/llama.cpp
g++ -O2 -std=c++17 "$SRC" -I include -I ggml/include \
  -L build/bin -lllama -lggml -lggml-base -lggml-cpu \
  -Wl,-rpath,/root/llama.cpp/build/bin -o /root/llama.cpp/build/bin/dory2_dump
echo built
OUT=${ROOT}/work/llama_layers
rm -rf "$OUT"; mkdir -p "$OUT"
/root/llama.cpp/build/bin/dory2_dump \
  ${ROOT}/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  "$OUT" "The capital of France is" 2>&1 | tail -40
