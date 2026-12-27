#!/usr/bin/env bash
set -eu
mkdir -p /usr/local/lib/xrt225
cp -a /root/xrt225/root/usr/lib/x86_64-linux-gnu/lib*.so* /usr/local/lib/xrt225/
echo /usr/local/lib/xrt225 > /etc/ld.so.conf.d/xrt225.conf
ldconfig
install -m 755 /root/xrt225/root/usr/bin/xclbinutil /usr/local/bin/xclbinutil
which xclbinutil
xclbinutil --version 2>&1 | head -2
