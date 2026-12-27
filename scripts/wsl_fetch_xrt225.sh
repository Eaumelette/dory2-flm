#!/usr/bin/env bash
set -u
mkdir -p /root/xrt225 && cd /root/xrt225 || exit 1
B=http://deb.debian.org/debian/pool/main/x/xrt
for f in libxrt-utils_2.25.0+dfsg-3_amd64.deb libxrt-utils-npu_2.25.0+dfsg-3_amd64.deb libxrt2_2.25.0+dfsg-3_amd64.deb; do
  curl -sL --fail --max-time 120 -O "$B/$f" && echo "got $f" || echo "FAIL $f"
done
for d in *.deb; do dpkg -x "$d" /root/xrt225/root 2>/dev/null; done
echo "== files"; find /root/xrt225/root -type f | head -40
echo "== xclbin candidates"; find /root/xrt225/root -name '*xclbin*' -o -name 'unwrapped' -type d
