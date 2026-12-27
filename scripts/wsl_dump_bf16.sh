#!/usr/bin/env bash
set -u
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT=${ROOT}/work/llama_layers_bf16
rm -rf "$OUT"; mkdir -p "$OUT"
/root/llama.cpp/build/bin/dory2_dump \
  ${ROOT}/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  "$OUT" "The capital of France is" > /tmp/dump_bf16.out 2> /tmp/dump_bf16.err
echo rc=$?
grep -E 'tokens|decode rc|top logits' /tmp/dump_bf16.err
grep -E '^  -?[0-9]' /tmp/dump_bf16.err | head -10
tail -3 /tmp/dump_bf16.err
