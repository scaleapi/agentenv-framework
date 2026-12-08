"""Load a snapshot saved on another host (another CPU model, even vendor) in a Modal VM sandbox.

Downloads the packed AVD folder from AVD_URL (a signed URL), checks its sha256, unpacks it over the image's AVD, then
boots from its "clean" snapshot N times and loads it N times on a cold-booted device. For each: did it really restore
(guest uptime at least the saved one), fall back to a cold boot, or hang?

    AVD_URL=... AVD_SHA256=... SAVED_UPTIME=58 .venv/bin/python spike/android/modal_cross.py [n]
"""
import os
import sys
import time

import modal

from modal_spike import CPU, HOST_MEMORY_MB, VM_MEMORY_MB, image, run

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

SCRIPT = r'''
set -uo pipefail
N="$1"; SAVED="$2"
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS=/opt/android-home/adbkey
ADB=/opt/android-sdk/platform-tools/adb; EMU=/opt/android-sdk/emulator/emulator
FLAGS=(-avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect -cores 4 -memory 4096
       -grpc 8554 -grpc-use-token)
lscpu | grep 'Model name'
start=$(date +%s)
curl -fsS --retry 3 -o /opt/avd.tar.zst "$AVD_URL"
echo "downloaded $(stat -c %s /opt/avd.tar.zst) bytes in $(( $(date +%s) - start ))s"
echo "$AVD_SHA256  /opt/avd.tar.zst" | sha256sum -c - || exit 1
start=$(date +%s)
rm -rf "$ANDROID_AVD_HOME/device.avd"
zstd -dc /opt/avd.tar.zst | tar -x -C "$ANDROID_AVD_HOME"
rm -f /opt/avd.tar.zst; echo "extracted in $(( $(date +%s) - start ))s; $(du -sh "$ANDROID_AVD_HOME/device.avd" | cut -f1)"
ls "$ANDROID_AVD_HOME/device.avd/snapshots"
df -h /tmp /opt | tail -2; free -m | sed -n 2p
[ -f "$ANDROID_USER_HOME/adbkey" ] || "$ADB" keygen "$ANDROID_USER_HOME/adbkey" >/dev/null 2>&1
"$ADB" start-server >/dev/null 2>&1

up() { "$ADB" shell cat /proc/uptime 2>/dev/null | cut -d' ' -f1 | cut -d. -f1; }
ready() {  # seconds budget; 0 when booted and accepting input
  local end=$(( $(date +%s) + $1 ))
  timeout "$1" "$ADB" wait-for-device || return 1
  until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] \
        && "$ADB" shell input keyevent 0 >/dev/null 2>&1; do
    [ "$(date +%s)" -lt "$end" ] || return 1; sleep 0.2
  done
}
verdict() {  # uptime -> restored / cold
  [ "${1:-0}" -ge "$SAVED" ] && echo restored || echo cold_boot
}
echo "mode,run,ready_s,uptime_s,result"
for i in $(seq 1 "$N"); do
  rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
  t=$(date +%s.%N)
  "$EMU" "${FLAGS[@]}" -snapshot clean -no-snapshot-save > /tmp/emu-$i.log 2>&1 & pid=$!
  if ready 300; then
    r=$(python3 -c "import time,sys; print(round(time.time()-float(sys.argv[1]),2))" "$t"); u=$(up)
    echo "boot_from_snapshot,$i,$r,$u,$(verdict "$u")"
  else
    echo "boot_from_snapshot,$i,HANG,NA,hang_300s"
  fi
  [ "$i" = 1 ] && grep -iE 'snapshot|incompat|cpu|feature' /tmp/emu-1.log | grep -v 'process resource' | head -8 | sed 's/^/  log: /'
  "$ADB" emu kill >/dev/null 2>&1; sleep 2; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
done
rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$EMU" "${FLAGS[@]}" -no-snapshot-load -no-snapshot-save > /tmp/emu-cold.log 2>&1 & pid=$!
ready 300 || { echo "cold boot for reloads never ready"; exit 1; }
for i in $(seq 1 "$N"); do
  t=$(date +%s.%N)
  out=$(timeout 120 "$ADB" emu avd snapshot load clean 2>&1 | tr -d '\r' | tr '\n' ' ')
  if ready 120; then
    r=$(python3 -c "import time,sys; print(round(time.time()-float(sys.argv[1]),2))" "$t"); u=$(up)
    echo "load_on_running,$i,$r,$u,$(verdict "$u") [$out]"
  else
    echo "load_on_running,$i,HANG,NA,hang [$out]"
  fi
done
"$ADB" emu kill >/dev/null 2>&1; sleep 2; kill "$pid" 2>/dev/null
'''


def main():
    secret = modal.Secret.from_dict({k: os.environ[k] for k in ("AVD_URL", "AVD_SHA256")})
    app = modal.App.lookup("android-emulator-spike", create_if_missing=True)
    sb = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=image, cpu=CPU, memory=VM_MEMORY_MB + HOST_MEMORY_MB, timeout=3600,
        runtime="vm", experimental_options={"enable_nested_virt": True}, secrets=[secret])
    print(f"sandbox {sb.object_id}", flush=True)
    try:
        run(sb, "cross-host snapshot", f"cat > /tmp/cross.sh <<'EOF'\n{SCRIPT}\nEOF\n"
                                       f"bash /tmp/cross.sh {N} {os.environ.get('SAVED_UPTIME', '58')}")
    finally:
        sb.terminate()
        print("\nsandbox terminated", flush=True)


if __name__ == "__main__":
    t = time.monotonic()
    main()
    print(f"total {time.monotonic() - t:.0f}s")
