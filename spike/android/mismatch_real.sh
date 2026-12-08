#!/usr/bin/env bash
# Mismatch cases on the real AVD (no files changed; -no-snapshot-save): same config, other RAM size, missing name.
set -uo pipefail
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS=/opt/android-home/adbkey
ADB=/opt/android-sdk/platform-tools/adb; EMU=/opt/android-sdk/emulator/emulator; SAVED=58
"$ADB" start-server >/dev/null 2>&1
up() { "$ADB" shell cat /proc/uptime 2>/dev/null | cut -d' ' -f1 | cut -d. -f1; }
ready() {
  local end=$(( $(date +%s) + 300 ))
  timeout 300 "$ADB" wait-for-device || return 1
  until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do
    [ "$(date +%s)" -lt "$end" ] || return 1; sleep 0.3
  done
}
case_run() {
  local label="$1"; shift
  rm -f /opt/android-home/avd/device.avd/*.lock
  local t; t=$(date +%s.%N)
  "$EMU" -avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect -cores 4 \
    -grpc 8554 -grpc-use-token -no-snapshot-save "$@" > /tmp/mm.log 2>&1 & local pid=$!
  if ready; then
    local r u; r=$(python3 -c "import time,sys; print(round(time.time()-float(sys.argv[1]),1))" "$t"); u=$(up)
    [ "${u:-0}" -ge "$SAVED" ] && v=restored || v=cold_boot
    echo "$label: $v in ${r}s (uptime ${u}s)"
  else
    echo "$label: HANG or exit"
  fi
  grep -iE 'snapshot' /tmp/mm.log | grep -viE 'QuickbootFileBacked' | head -3 | sed 's/^/    log: /'
  "$ADB" emu kill >/dev/null 2>&1; sleep 2; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
case_run "control (same config)"   -memory 4096 -snapshot clean
case_run "RAM 3072 instead of 4096" -memory 3072 -snapshot clean
case_run "cores 2 instead of 4"     -memory 4096 -cores 2 -snapshot clean
case_run "snapshot name missing"    -memory 4096 -snapshot nosuch
