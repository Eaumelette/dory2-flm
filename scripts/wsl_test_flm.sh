#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
export FLM_CONFIG_PATH=/root/flmapp/src
export FLM_MODEL_PATH=/root/flmapp
mkdir -p /root/flmapp/models /root/flmapp/src/xclbins/Dory2.0-4B-NPU2
ln -sfn ${ROOT}/out/dory2-bf16 /root/flmapp/models/Dory2.0-4B-NPU2
F=/root/flmapp/build/flm
echo "== flm list (grep dory)"
$F list 2>&1 | grep -i -A2 dory | head -6
echo "== flm run attempt"
timeout 180 $F run dory2:4b -p "The capital of France is" -n 4 --temp 0 2>&1 | tail -25
echo "rc=$?"
