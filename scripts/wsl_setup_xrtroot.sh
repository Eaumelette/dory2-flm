#!/usr/bin/env bash
# Build /root/xrtroot (XRT 2.25 headers+libs from Debian debs extracted in /root/xrt225) + xrt.pc
set -eu
rm -rf /root/xrtroot
mkdir -p /root/xrtroot/include /root/xrtroot/lib/pkgconfig
cp -a /root/xrt225/root/usr/include/xrt /root/xrtroot/include/
cp -a /root/xrt225/root/usr/lib/x86_64-linux-gnu/. /root/xrtroot/lib/
cat > /root/xrtroot/lib/pkgconfig/xrt.pc <<'EOF'
prefix=/root/xrtroot
exec_prefix=${prefix}
libdir=${prefix}/lib
includedir=${prefix}/include
Name: XRT
Description: Xilinx RunTime 2.25 (Debian)
Version: 2.25.0
Libs: -L${libdir} -lxrt_core -lxrt_coreutil
Cflags: -I${includedir}
EOF
ls /root/xrtroot/lib/libxrt_coreutil.so /root/xrtroot/lib/libxrt_core.so /root/xrtroot/include/xrt/xrt_bo.h > /dev/null
echo XRTROOT_OK
