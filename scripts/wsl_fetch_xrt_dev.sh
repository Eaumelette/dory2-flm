#!/usr/bin/env bash
set -u
cd /root/xrt225 || exit 1
curl -sL --fail --max-time 120 -O http://deb.debian.org/debian/pool/main/x/xrt/libxrt-dev_2.25.0+dfsg-3_amd64.deb && echo got_dev || echo FAIL
dpkg -x libxrt-dev_2.25.0+dfsg-3_amd64.deb /root/xrt225/root 2>/dev/null
echo "== includes:"; find /root/xrt225/root/usr/include -name 'xrt_ext.h' -o -name 'xrt_bo.h' | head -5
echo "== libs:"; ls /root/xrt225/root/usr/lib/x86_64-linux-gnu | grep -E 'libxrt_coreutil' | head -5
