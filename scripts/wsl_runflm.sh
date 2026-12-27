#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
export FLM_CONFIG_PATH=/root/flmapp/src/model_list.json
export FLM_MODEL_PATH=/root/flmapp
export FLM_XCLBIN_PATH=/root/flmapp/src/xclbins
ln -sfn ${ROOT}/out/dory2-bf16 /root/flmapp/models/Dory2.0-4B-NPU2
F=/root/flmapp/build/flm
echo "== list"; $F list 2>&1 | grep -i -B1 -A1 dory | head -8
echo "== run (pipe prompt, 180s timeout)"
printf 'The capital of France is\n/bye\n' | timeout 260 $F run dory2:4b 2>&1 | head -80
echo "rc=$?"
