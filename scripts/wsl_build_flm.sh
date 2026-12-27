#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Try to build the flm application (Linux/WSL) with the dory2 engine registered.
set +u
export PATH=/root/.cargo/bin:$PATH
export PKG_CONFIG_PATH=/root/xrtroot/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
SRC=${ROOT}/vendor/FastFlowLM
APP=/root/flmapp
mkdir -p "$APP"
rm -rf "$APP/src" "$APP/third_party"
cp -a "$SRC/src" "$APP/"
cp -a "$SRC/third_party" "$APP/"
cp -f /root/flm/FastFlowLM/flm-dev-kit/FLM_DLL/build/dory2_npu/lib/libdory2_npu.so "$APP/src/lib/xrt/" 2>/dev/null
if grep -q '/usr/usr/include' "$APP/build/CMakeCache.txt" 2>/dev/null; then rm -rf "$APP/build"; fi
cmake -S "$APP/src" -B "$APP/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFLM_VERSION=1.0.17-dory2 -DNPU_VERSION=1.0.17 \
  -DXRT_INCLUDE_DIR=/root/xrtroot/include -DXRT_LIB_DIR=/root/xrtroot/lib \
  -DFLM_ENABLE_AUDIO=OFF -DFLM_ENABLE_CORE=OFF -DFLM_ENABLE_OGA_HIPEP=OFF \
  > /root/flm_cfg.log 2>&1
cfg=$?
echo "cfg_rc=$cfg"
tail -30 /root/flm_cfg.log
if [ "$cfg" != "0" ]; then exit 1; fi
cmake --build "$APP/build" -j 12 --target flm > /root/flm_bld.log 2>&1
bld=$?
echo "build_rc=$bld"
tail -35 /root/flm_bld.log
ls -la "$APP/build/src/flm" "$APP/build/bin" 2>&1 | head -10
