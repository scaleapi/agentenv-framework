#!/usr/bin/env bash
# one cold boot of the pinned AVD; prints seconds to adb-visible, boot_completed and boot animation stopped.
set -uo pipefail

GPU="${1:-swiftshader_indirect}"
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_HOME=/opt/android-sdk
export ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
ADB=/opt/a0a/scripts/adbt
export ADB_VENDOR_KEYS="$ANDROID_USER_HOME/adbkey"
[ -f "$ADB_VENDOR_KEYS" ] || "$ADB" keygen "$ADB_VENDOR_KEYS" >/dev/null 2>&1
rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$ADB" start-server >/dev/null 2>&1

LOG=/opt/a0a/results/emulator-$(date +%s).log
t0=$(date +%s.%N)
"$ANDROID_SDK_ROOT/emulator/emulator" -avd device -no-window -no-audio -no-boot-anim -no-snapshot -wipe-data \
  -accel on -gpu "$GPU" -cores 4 -memory 4096 -grpc 8554 -grpc-use-token >"$LOG" 2>&1 &
EMU=$!

since() { python3 -c "import time,sys; print(round(time.time()-float(sys.argv[1]),1))" "$t0"; }
deadline=$(( $(date +%s) + 600 ))
alive() { kill -0 "$EMU" 2>/dev/null; }

timeout 600 "$ADB" wait-for-device; t_adb=$(since)
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do
  alive || { echo "emulator exited"; tail -20 "$LOG"; exit 1; }
  [ "$(date +%s)" -lt "$deadline" ] || { echo "timeout waiting for boot_completed"; tail -20 "$LOG"; kill "$EMU"; exit 1; }
  sleep 0.5
done; t_boot=$(since)
t_anim=NA
for _ in $(seq 120); do
  [ "$(ADB_TIMEOUT=10 "$ADB" shell getprop init.svc.bootanim 2>/dev/null | tr -d '\r')" = "stopped" ] && { t_anim=$(since); break; }
  sleep 0.5
done

echo "gpu=$GPU adb_visible_s=$t_adb boot_completed_s=$t_boot bootanim_stopped_s=$t_anim"
"$ADB" shell getprop ro.build.version.release | tr -d '\r' | sed 's/^/android=/'
"$ADB" shell wm size | tr -d '\r'
"$ADB" shell id | tr -d '\r'
grep -iE 'accel|kvm|gpu|grpc' "$LOG" | head -8
ADB_TIMEOUT=20 "$ADB" emu kill >/dev/null 2>&1
for _ in $(seq 30); do alive || break; sleep 1; done
alive && { kill -9 "$EMU"; echo "emulator didn't stop; killed"; }
wait "$EMU" 2>/dev/null; echo "stopped"
