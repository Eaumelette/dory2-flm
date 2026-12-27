#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
BIN=/root/flm/FastFlowLM/flm-dev-kit/FLM_DLL/build/dory2_npu/bin/dory2_host_run
export LD_LIBRARY_PATH=/root/flm/FastFlowLM/src/lib/xrt:/root/xrtroot/lib:${LD_LIBRARY_PATH:-}
time "$BIN" ${ROOT}/out/dory2-bf16 1784,8961,1307,5498,1395 8
echo "rc=$?"
