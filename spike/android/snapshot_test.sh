#!/usr/bin/env bash
# save a "clean" snapshot, then time N boots from it and N reloads of it on a running device.
# A load is real when the guest's uptime carries the saved one (a cold boot restarts it near zero).
set -uo pipefail

N="${1:-20}"; GPU="${2:-swiftshader_indirect}"
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_HOME=/opt/android-sdk
export ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS="$ANDROID_USER_HOME/adbkey"
ADB=/opt/a0a/scripts/adbt; EMU_BIN="$ANDROID_SDK_ROOT/emulator/emulator"
FLAGS=(-avd device -no-window -no-audio -no-boot-anim -accel on -gpu "$GPU" -cores 4 -memory 4096 -grpc 8554 -grpc-use-token)
OUT=/opt/a0a/results/snapshot-$GPU.csv
LOG=/opt/a0a/results/snapshot-$GPU.log
: > "$LOG"
"$ADB" start-server >/dev/null 2>&1

now() { date +%s.%N; }
secs() { python3 -c "import sys; print(round(float(sys.argv[2])-float(sys.argv[1]),2))" "$1" "$2"; }
uptime_s() { "$ADB" shell cat /proc/uptime 2>/dev/null | cut -d' ' -f1 | cut -d. -f1; }
booted() { [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; }
wait_ready() {
  local end=$(( $(date +%s) + 300 ))
  timeout 300 "$ADB" wait-for-device
  until booted && "$ADB" shell input keyevent 0 >/dev/null 2>&1; do
    [ "$(date +%s)" -lt "$end" ] || return 1
    sleep 0.2
  done
}
stop_emu() { "$ADB" emu kill >/dev/null 2>&1; for _ in $(seq 30); do kill -0 "$1" 2>/dev/null || break; sleep 1; done; kill -9 "$1" 2>/dev/null; wait "$1" 2>/dev/null; rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock; }

# 1. Fresh boot, settle, save.
rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$EMU_BIN" "${FLAGS[@]}" -wipe-data -no-snapshot-load >>"$LOG" 2>&1 & pid=$!
wait_ready || { echo "FATAL: first boot never ready"; exit 1; }
sleep 30
"$ADB" shell settings put global window_animation_scale 0
"$ADB" shell settings put global transition_animation_scale 0
"$ADB" shell settings put global animator_duration_scale 0
saved_uptime=$(uptime_s)
t=$(now); "$ADB" emu avd snapshot save clean >>"$LOG" 2>&1; save_s=$(secs "$t" "$(now)")
stop_emu "$pid"
snap_mb=$(du -sm "$ANDROID_AVD_HOME/device.avd/snapshots/clean" | cut -f1)
echo "mode,run,ready_s,uptime_s,loaded" > "$OUT"
echo "saved: uptime=${saved_uptime}s save_s=$save_s size_mb=$snap_mb"

# 2. Boot from the snapshot N times.
for i in $(seq 1 "$N"); do
  t=$(now)
  "$EMU_BIN" "${FLAGS[@]}" -snapshot clean -no-snapshot-save >>"$LOG" 2>&1 & pid=$!
  if wait_ready; then
    r=$(secs "$t" "$(now)"); u=$(uptime_s)
    [ "${u:-0}" -ge "$saved_uptime" ] && l=yes || l=no
  else r=FAIL; u=NA; l=no; fi
  echo "boot_from_snapshot,$i,$r,$u,$l" >> "$OUT"
  stop_emu "$pid"
done

# 3. Cold boot once, then reload the snapshot N times on the running device.
"$EMU_BIN" "${FLAGS[@]}" -no-snapshot-load -no-snapshot-save >>"$LOG" 2>&1 & pid=$!
wait_ready || { echo "FATAL: cold boot for reloads never ready"; exit 1; }
for i in $(seq 1 "$N"); do
  "$ADB" shell input keyevent 3 >/dev/null 2>&1
  t=$(now)
  "$ADB" emu avd snapshot load clean >>"$LOG" 2>&1
  if wait_ready; then
    r=$(secs "$t" "$(now)"); u=$(uptime_s)
    [ "${u:-0}" -ge "$saved_uptime" ] && [ "${u:-0}" -lt $((saved_uptime + 60)) ] && l=yes || l=no
  else r=FAIL; u=NA; l=no; fi
  echo "load_on_running,$i,$r,$u,$l" >> "$OUT"
done
stop_emu "$pid"

python3 - "$OUT" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for mode in ("boot_from_snapshot", "load_on_running"):
    mine = [r for r in rows if r["mode"] == mode]
    ok = sorted(float(r["ready_s"]) for r in mine if r["ready_s"] != "FAIL")
    loaded = sum(r["loaded"] == "yes" for r in mine)
    q = statistics.quantiles(ok, n=20, method="inclusive") if len(ok) > 1 else [0] * 19
    print(f"{mode}: n={len(mine)} ready={len(ok)} really_loaded={loaded} "
          f"p50={statistics.median(ok):.2f}s p95={q[18]:.2f}s max={ok[-1]:.2f}s")
PY
cat "$OUT"
