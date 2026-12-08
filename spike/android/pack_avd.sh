#!/usr/bin/env bash
# Pack the AVD folder (disks, qcow2 overlays and the saved "clean" snapshot) for loading on another host.
set -euo pipefail
command -v zstd >/dev/null || apt-get install -y -qq zstd >/dev/null
cd /opt/android-home/avd
ls device.avd/snapshots
du -sh device.avd
lscpu | grep -E 'Model name'
start=$(date +%s)
tar --exclude='*.lock' -cf - device.ini device.avd | zstd -q -T0 -3 -o /opt/a0a/avd.tar.zst -f
echo "packed in $(( $(date +%s) - start ))s: $(stat -c %s /opt/a0a/avd.tar.zst) bytes"
sha256sum /opt/a0a/avd.tar.zst
