#!/usr/bin/env bash
# install pinned grpc into a venv, generate the emulator stubs, boot from the clean snapshot, run shot_bench.py.
set -uo pipefail
N="${1:-50}"; GPU="${2:-swiftshader_indirect}"
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_HOME=/opt/android-sdk
export ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS="$ANDROID_USER_HOME/adbkey"
ADB="$ANDROID_SDK_ROOT/platform-tools/adb"
V=/opt/a0a/venv/bin

[ -x "$V/pip" ] || python3 -m venv /opt/a0a/venv
"$V/pip" install -q grpcio==1.84.0 grpcio-tools==1.84.0 2>&1 | tail -2
"$V/pip" freeze | grep -iE 'grpc|protobuf'
mkdir -p /opt/a0a/gen
"$V/python" -m grpc_tools.protoc -I "$ANDROID_SDK_ROOT/emulator/lib" --python_out=/opt/a0a/gen \
  --grpc_python_out=/opt/a0a/gen "$ANDROID_SDK_ROOT/emulator/lib/emulator_controller.proto" || exit 1

rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$ADB" start-server >/dev/null 2>&1
"$ANDROID_SDK_ROOT/emulator/emulator" -avd device -no-window -no-audio -no-boot-anim -accel on -gpu "$GPU" \
  -cores 4 -memory 4096 -grpc 8554 -grpc-use-token -snapshot clean -no-snapshot-save \
  >/opt/a0a/results/shot-emulator.log 2>&1 & pid=$!
timeout 120 "$ADB" wait-for-device
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do sleep 0.5; done
sleep 5
"$V/python" -I /opt/a0a/scripts/shot_bench.py "$N" 2>&1 | tee /opt/a0a/results/shots-$GPU.txt
ls -la /opt/a0a/results/shots/
"$ADB" emu kill >/dev/null 2>&1; wait "$pid" 2>/dev/null; echo stopped
