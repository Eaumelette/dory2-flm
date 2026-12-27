#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
echo "==== setup log"; tail -15 /tmp/kernel_setup.log 2>/dev/null || echo "no setup log"
echo "==== build log"; tail -25 /tmp/kernel_build.log 2>/dev/null || echo "no build log"
echo "==== xclbins"; find ${ROOT}/vendor/FastFlowLM/flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512/build -name '*.xclbin' 2>/dev/null | head -5
