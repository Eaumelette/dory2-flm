#!/usr/bin/env bash
set -u
cd /root/xrt225 || exit 1
B=http://deb.debian.org/debian/pool/main/b/boost1.92
for f in libboost-filesystem1.92.0_1.92.0-4+b1_amd64.deb libboost-program-options1.92.0_1.92.0-4+b1_amd64.deb; do
  curl -sL --fail --max-time 120 -O "$B/$f" && echo "got $f" || echo "FAIL $f"
done
for d in libboost-*_1.92*.deb; do dpkg -x "$d" /root/xrt225/root 2>/dev/null; done
L=/root/xrt225/root/usr/lib/x86_64-linux-gnu
X=/root/xrt225/root/usr/bin/xclbinutil
LD_LIBRARY_PATH="$L" "$X" --version 2>&1 | head -3
echo "--- ldd missing:"
LD_LIBRARY_PATH="$L" ldd "$X" 2>&1 | grep -i 'not found' | head -5
