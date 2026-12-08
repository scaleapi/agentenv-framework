#!/usr/bin/env bash
# boot from snapshot and probe host/network endpoints from inside the phone,
# with the adb server on TCP and then on a unix socket.
set -uo pipefail
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS=/opt/android-home/adbkey
ADB=/opt/android-sdk/platform-tools/adb

# Runs inside the phone as the adb shell user.
cat > /opt/a0a/scripts/guest_probe.sh <<'GUEST'
probe() {
  out=$(printf "$4" | timeout 6 nc -w 3 "$2" "$3" 2>&1 | head -c 160 | tr '\r\n\000' '   ' | sed 's/[^ -~]/?/g')
  echo "$1 $2:$3 -> [${out:-<connected, no reply>}]"
}
id
echo "ro.adb.secure=$(getprop ro.adb.secure) ro.debuggable=$(getprop ro.debuggable)"
probe adb-server  10.0.2.2 5037 '000chost:version'
probe emu-console 10.0.2.2 5554 'help\r\nquit\r\n'
probe emu-adb     10.0.2.2 5555 ''
probe emu-grpc    10.0.2.2 8554 'PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n'
probe host-ssh    10.0.2.2 22   ''
probe ec2-imds    169.254.169.254 80 'GET /latest/meta-data/ HTTP/1.0\r\nHost: 169.254.169.254\r\n\r\n'
probe internet    1.1.1.1 443 ''
GUEST

boot() {
  rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
  /opt/android-sdk/emulator/emulator -avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect \
    -cores 4 -memory 4096 -grpc 8554 -grpc-use-token -snapshot clean -no-snapshot-save >/opt/a0a/results/iso-emulator.log 2>&1 &
  pid=$!
  [ -n "${ADB_SERVER_SOCKET:-}" ] && { sleep 3; "$ADB" connect 127.0.0.1:5555; export ANDROID_SERIAL=127.0.0.1:5555; }
  timeout 120 "$ADB" wait-for-device || { echo "device never appeared"; return 1; }
  local end=$(( $(date +%s) + 120 ))
  until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do [ "$(date +%s)" -lt "$end" ] || { echo "never booted"; return 1; }; sleep 0.5; done
}
probe() {
  "$ADB" push /opt/a0a/scripts/guest_probe.sh /data/local/tmp/probe.sh >/dev/null
  "$ADB" shell sh /data/local/tmp/probe.sh
}

echo "== 1. adb server on TCP (default)"
"$ADB" kill-server >/dev/null 2>&1; "$ADB" start-server >/dev/null 2>&1
boot && { echo "-- host listeners"; ss -ltnp | awk 'NR>1{print $4, $6}' | grep -E 'adb|qemu' | sed 's/,fd=[0-9]*//g'; probe; }
"$ADB" emu kill >/dev/null 2>&1; wait "$pid" 2>/dev/null

echo "== 2. adb server on a unix socket"
"$ADB" kill-server >/dev/null 2>&1
export ADB_SERVER_SOCKET=localfilesystem:/opt/a0a/adb.sock
"$ADB" start-server >/dev/null 2>&1
boot && { echo "-- host listeners"; ss -ltnp | awk 'NR>1{print $4, $6}' | grep -E 'adb|qemu' | sed 's/,fd=[0-9]*//g'; probe; }
"$ADB" emu kill >/dev/null 2>&1; sleep 3; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; "$ADB" kill-server; echo stopped
