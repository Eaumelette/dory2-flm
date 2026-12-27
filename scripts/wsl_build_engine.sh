#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Build dory2_npu (host engine + harness) inside WSL from a copy with LF line endings.
set -u
SRC=${ROOT}/vendor/FastFlowLM
DST=/root/flm/FastFlowLM
mkdir -p "$DST/flm-dev-kit" "$DST/src/lib/xrt"
rm -rf "$DST/flm-dev-kit/FLM_DLL"
cp -a "$SRC/flm-dev-kit/FLM_DLL" "$DST/flm-dev-kit/"
for f in libaiebu.a libq4_npu_eXpress.so; do cp -f "$SRC/src/lib/xrt/$f" "$DST/src/lib/xrt/"; done
find "$DST/flm-dev-kit/FLM_DLL" -type f \( -name '*.sh' -o -name '*.mk' -o -name 'Makefile' -o -name '*.py' -o -name '*.cmake' \) -exec sed -i 's/\r$//' {} +
rm -rf /root/xrtroot; mkdir -p /root/xrtroot/include /root/xrtroot/lib
cp -a /root/xrt225/root/usr/include/xrt /root/xrtroot/include/
cp -a /root/xrt225/root/usr/lib/x86_64-linux-gnu/* /root/xrtroot/lib/ 2>/dev/null
ls /root/xrtroot/include/xrt/xrt_bo.h /root/xrtroot/include/xrt/experimental/xrt_ext.h > /dev/null
cd "$DST/flm-dev-kit/FLM_DLL/detail/dory2_npu" || exit 1
make XRT_ROOT=/root/xrtroot clean > /dev/null 2>&1
echo "== engine"
make XRT_ROOT=/root/xrtroot -j8 2>&1 | tail -30
echo "== harness"
make XRT_ROOT=/root/xrtroot harness 2>&1 | tail -20
ls -la "$DST/flm-dev-kit/FLM_DLL/build/dory2_npu/lib" "$DST/flm-dev-kit/FLM_DLL/build/dory2_npu/bin" 2>&1
