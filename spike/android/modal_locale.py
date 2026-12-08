"""Which ways of setting the device locale take effect, and at what cost, on the pinned image in a Modal VM sandbox.

    .venv/bin/python spike/android/modal_locale.py
"""
import modal

from modal_spike import CPU, HOST_MEMORY_MB, VM_MEMORY_MB, image, run

SCRIPT = r'''
set -uo pipefail
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_VENDOR_KEYS=/opt/android-home/adbkey
ADB=/opt/android-sdk/platform-tools/adb
[ -f "$ADB_VENDOR_KEYS" ] || "$ADB" keygen "$ADB_VENDOR_KEYS" >/dev/null 2>&1
"$ADB" start-server >/dev/null 2>&1
/opt/android-sdk/emulator/emulator -avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect \
  -cores 4 -memory 4096 -no-snapshot >/tmp/emu.log 2>&1 &
timeout 300 "$ADB" wait-for-device
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do sleep 0.5; done
s() { "$ADB" shell "$@" 2>&1 | tr -d '\r'; }
loc() { s am get-config | grep -m1 '^config:' | tr '-' '\n' | grep -m1 -E '^[a-z]{2}(_r?[A-Z]{2})?$|^r[A-Z]{2}$|^b\+' ; s am get-config | grep -m1 '^config:' | cut -c1-90; }
echo "before:"; loc
echo "  persist.sys.locale='$(s getprop persist.sys.locale)' system_locales='$(s settings get system system_locales)'"

echo "1. su 0 setprop persist.sys.locale ja-JP (no restart):"
s su 0 setprop persist.sys.locale ja-JP; sleep 2; loc

echo "2. settings put system system_locales ja-JP (no restart):"
s settings put system system_locales ja-JP; sleep 2; loc

echo "3. setprop + framework restart (su 0 stop; su 0 start):"
start=$(date +%s.%N)
s su 0 stop; sleep 1; s su 0 start
sleep 3
until s service check activity | grep -q found && s am get-config | grep -q '^config:' \
      && s input keyevent 0 >/dev/null 2>&1 && [ "$(s getprop sys.boot_completed)" = "1" ]; do sleep 0.5; done
echo "   framework back in $(python3 -c "import time,sys; print(round(time.time()-float(sys.argv[1]),1))" "$start")s"
loc
echo "   timezone still: $(s getprop persist.sys.timezone)"
"$ADB" emu kill >/dev/null 2>&1
'''


def main():
    app = modal.App.lookup("android-emulator-spike", create_if_missing=True)
    sb = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=image, cpu=CPU, memory=VM_MEMORY_MB + HOST_MEMORY_MB, timeout=1800,
        runtime="vm", experimental_options={"enable_nested_virt": True})
    try:
        run(sb, "locale", f"cat > /tmp/locale.sh <<'EOF'\n{SCRIPT}\nEOF\nbash /tmp/locale.sh")
    finally:
        sb.terminate()
        print("\nsandbox terminated", flush=True)


if __name__ == "__main__":
    main()
