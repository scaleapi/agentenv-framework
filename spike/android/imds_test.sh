#!/usr/bin/env bash
# from inside the phone, try the IMDSv2 token handshake and read only instance-id (never credentials).
set -uo pipefail
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_SERVER_SOCKET=localfilesystem:/opt/a0a/adb.sock ANDROID_SERIAL=127.0.0.1:5555
ADB=/opt/android-sdk/platform-tools/adb

cat > /opt/a0a/scripts/guest_imds.sh <<'GUEST'
H=169.254.169.254
resp=$(printf 'PUT /latest/api/token HTTP/1.0\r\nHost: %s\r\nX-aws-ec2-metadata-token-ttl-seconds: 60\r\n\r\n' $H | timeout 6 nc -w 3 $H 80)
echo "token request: $(echo "$resp" | head -1 | tr -d '\r')"
tok=$(echo "$resp" | tail -1 | tr -d '\r\n')
echo "token length: ${#tok} (value not printed)"
[ -n "$tok" ] || exit 0
resp=$(printf 'GET /latest/meta-data/instance-id HTTP/1.0\r\nHost: %s\r\nX-aws-ec2-metadata-token: %s\r\n\r\n' $H "$tok" | timeout 6 nc -w 3 $H 80)
echo "instance-id request: $(echo "$resp" | head -1 | tr -d '\r') -> $(echo "$resp" | tail -1)"
GUEST

echo "host IMDS settings:"
TOKEN=$(curl -s -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)
echo "  hop limit applies to the host's own requests; host sees instance-id: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)"
unset TOKEN

rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
"$ADB" start-server >/dev/null 2>&1
/opt/android-sdk/emulator/emulator -avd device -no-window -no-audio -no-boot-anim -accel on -gpu swiftshader_indirect \
  -cores 4 -memory 4096 -grpc 8554 -grpc-use-token -snapshot clean -no-snapshot-save >/opt/a0a/results/imds-emulator.log 2>&1 &
pid=$!
sleep 3; "$ADB" connect 127.0.0.1:5555 >/dev/null
timeout 120 "$ADB" wait-for-device
end=$(( $(date +%s) + 120 ))
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "never booted"; break; }; sleep 0.5
done
echo "from inside the phone:"
"$ADB" push /opt/a0a/scripts/guest_imds.sh /data/local/tmp/imds.sh >/dev/null 2>&1
"$ADB" shell sh /data/local/tmp/imds.sh
"$ADB" shell rm /data/local/tmp/imds.sh
kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; "$ADB" kill-server; echo stopped
