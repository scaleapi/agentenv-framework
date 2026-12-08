#!/usr/bin/env bash
# Identity (su, adbd root, adb key) and settings (timezone, locale) on the pinned image, booted from the snapshot.
set -uo pipefail
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS=/opt/android-home/adbkey
ADB=/opt/android-sdk/platform-tools/adb
rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$ADB" start-server >/dev/null 2>&1
/opt/android-sdk/emulator/emulator -avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect \
  -cores 4 -memory 4096 -grpc 8554 -grpc-use-token -snapshot clean -no-snapshot-save >/opt/a0a/results/id-emulator.log 2>&1 &
pid=$!
timeout 120 "$ADB" wait-for-device
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do sleep 0.5; done
s() { "$ADB" shell "$@" 2>&1 | tr -d '\r'; }

echo "== identity"
echo "adb shell id:          $(s id | cut -d' ' -f1-2)"
echo "su binary:             $(s which su)"
echo "su 0 id:               $(s su 0 id | cut -d' ' -f1-2)"
echo "ro.adb.secure:         $(s getprop ro.adb.secure)  ro.debuggable: $(s getprop ro.debuggable)  ro.build.type: $(s getprop ro.build.type)"
echo "adbd uid:              $(s ps -A -o USER,NAME | grep -w adbd)"
echo "service.adb.root:      '$(s getprop service.adb.root)'"
echo "adb key on device:     $(s su 0 ls /data/misc/adb/ 2>&1 | tr '\n' ' ')"
echo "-- adb with no vendor key (fresh server, empty key dir):"
"$ADB" kill-server >/dev/null 2>&1
mkdir -p /tmp/nokey && HOME=/tmp/nokey ANDROID_USER_HOME=/tmp/nokey ADB_VENDOR_KEYS= "$ADB" start-server >/dev/null 2>&1
HOME=/tmp/nokey ANDROID_USER_HOME=/tmp/nokey ADB_VENDOR_KEYS= timeout 20 "$ADB" wait-for-device 2>&1
echo "   devices: $(HOME=/tmp/nokey ANDROID_USER_HOME=/tmp/nokey ADB_VENDOR_KEYS= "$ADB" devices | tail -n +2 | tr '\n' ' ')"
echo "   shell:   $(HOME=/tmp/nokey ANDROID_USER_HOME=/tmp/nokey ADB_VENDOR_KEYS= timeout 10 "$ADB" shell id 2>&1 | tr -d '\r' | cut -d' ' -f1)"
HOME=/tmp/nokey ANDROID_USER_HOME=/tmp/nokey "$ADB" kill-server >/dev/null 2>&1
"$ADB" start-server >/dev/null 2>&1; timeout 20 "$ADB" wait-for-device

echo "== timezone"
echo "before: $(s getprop persist.sys.timezone) / $(s date +%Z)"
s su 0 setprop persist.sys.timezone Asia/Tokyo
sleep 1
echo "after setprop: prop=$(s getprop persist.sys.timezone) date=$(s date +%Z) java=$(s su 0 cmd alarm get-time-zone 2>/dev/null)"
s su 0 service call alarm 3 s16 Asia/Tokyo >/dev/null 2>&1
echo "after AlarmManager.setTimeZone: date=$(s date +%Z)"

echo "== locale"
echo "before: persist.sys.locale='$(s getprop persist.sys.locale)' ro.product.locale=$(s getprop ro.product.locale)"
echo "settings system_locales: '$(s settings get system system_locales)'"
s su 0 setprop persist.sys.locale ja-JP
echo "after setprop (no restart): $(s su 0 dumpsys activity configuration 2>/dev/null | grep -m1 -oE 'mGlobalConfig.*' | grep -oE '\[[a-z_A-Z,-]+\]' | head -1)"
start=$(date +%s)
s su 0 setprop ctl.restart zygote
sleep 3
until [ "$(s getprop sys.boot_completed)" = "1" ] && s input keyevent 0 >/dev/null 2>&1; do sleep 0.5; done
echo "after zygote restart ($(( $(date +%s) - start ))s): $(s su 0 dumpsys activity configuration 2>/dev/null | grep -m1 -oE 'mGlobalConfig.*' | grep -oE '\[[a-z_A-Z,-]+\]' | head -1)"
echo "cmd locale: $(s cmd locale help 2>&1 | head -3 | tr '\n' ' ')"

"$ADB" emu kill >/dev/null 2>&1; wait "$pid" 2>/dev/null; echo stopped
