#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
set +u
xclbinutil --version 2>&1 | head -2
P=${ROOT}/vendor/FastFlowLM/flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512/build/bitstream/from_iron
find / -name 'dequant.xclbin' 2>/dev/null | head -3
cd "$P" || exit 1
tail -3 /tmp/aiecc2.log | cut -c1-120
ls -la dequant.mlir.prj | head -8
echo "--- manual xclbinutil to /tmp"
xclbinutil --add-replace-section MEM_TOPOLOGY:JSON:$P/dequant.mlir.prj/mem_topology.json --add-kernel $P/dequant.mlir.prj/kernels.json --add-replace-section AIE_PARTITION:JSON:$P/dequant.mlir.prj/aie_partition.json --force --output /tmp/test.xclbin > /tmp/xcl2.log 2>&1
echo "rc=$?"; tail -5 /tmp/xcl2.log; ls -la /tmp/test.xclbin 2>&1
