#!/usr/bin/env bash
# run the emulator and its adb server inside a network namespace with egress rules, then probe from inside the phone.
# Expect: host services, IMDS and private ranges blocked; the phone's own ports, adb, gRPC screenshots and internet still work.
set -uo pipefail
NS=phone1; HV=veth-h1; PV=veth-p1; HOST_IP=10.200.0.1; NS_IP=10.200.0.2; NET=10.200.0.0/30
IF=$(ip route show default | awk '{print $5; exit}')
ETH_IP=$(ip -4 -o addr show "$IF" | awk '{print $4}' | cut -d/ -f1)
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_USER_HOME=/opt/android-home ANDROID_AVD_HOME=/opt/android-home/avd
export ADB_SERVER_SOCKET=localfilesystem:/opt/a0a/adb-$NS.sock ANDROID_SERIAL=127.0.0.1:5555
ADB=/opt/android-sdk/platform-tools/adb
command -v iptables >/dev/null || { echo "no iptables"; exit 1; }

cleanup() {
  ip netns pids "$NS" 2>/dev/null | xargs -r kill 2>/dev/null; sleep 2
  iptables -D FORWARD -i "$HV" -j A0A_FWD 2>/dev/null; iptables -D FORWARD -o "$HV" -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT 2>/dev/null
  iptables -D INPUT -i "$HV" -j A0A_IN 2>/dev/null
  iptables -F A0A_FWD 2>/dev/null; iptables -X A0A_FWD 2>/dev/null; iptables -F A0A_IN 2>/dev/null; iptables -X A0A_IN 2>/dev/null
  iptables -t nat -D POSTROUTING -s "$NET" -o "$IF" -j MASQUERADE 2>/dev/null
  ip link del "$HV" 2>/dev/null; ip netns del "$NS" 2>/dev/null; rm -f "/opt/a0a/adb-$NS.sock"
}
cleanup

# Namespace with its own loopback, a veth to the host, and a default route out through it.
ip netns add "$NS"
# ip netns exec bind-mounts this over /etc/resolv.conf; the host's points at 127.0.0.53, which the namespace lacks.
mkdir -p "/etc/netns/$NS"; echo "nameserver 1.1.1.1" > "/etc/netns/$NS/resolv.conf"
ip link add "$HV" type veth peer name "$PV"; ip link set "$PV" netns "$NS"
ip addr add "$HOST_IP/30" dev "$HV"; ip link set "$HV" up
ip -n "$NS" addr add "$NS_IP/30" dev "$PV"; ip -n "$NS" link set "$PV" up; ip -n "$NS" link set lo up
ip -n "$NS" route add default via "$HOST_IP"
sysctl -qw net.ipv4.ip_forward=1

# Egress: internet only. Nothing to the host itself, link-local (IMDS) or private ranges.
iptables -N A0A_FWD; iptables -N A0A_IN
for d in 169.254.0.0/16 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10; do iptables -A A0A_FWD -d "$d" -j DROP; done
iptables -A A0A_FWD -j ACCEPT
iptables -A A0A_IN -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; iptables -A A0A_IN -j DROP
iptables -I FORWARD 1 -i "$HV" -j A0A_FWD
iptables -I FORWARD 1 -o "$HV" -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
iptables -I INPUT 1 -i "$HV" -j A0A_IN
iptables -t nat -A POSTROUTING -s "$NET" -o "$IF" -j MASQUERADE

cat > /opt/a0a/scripts/guest_probe_ns.sh <<GUEST
probe() {
  out=\$(printf "\$4" | timeout 6 nc -w 3 "\$2" "\$3" 2>&1 | head -c 100 | tr '\r\n\000' '   ' | sed 's/[^ -~]/?/g')
  echo "\$1 \$2:\$3 -> [\${out:-<no reply / blocked>}]"
}
probe adb-server-tcp 10.0.2.2 5037 '000chost:version'
probe emu-console    10.0.2.2 5554 ''
probe emu-adb        10.0.2.2 5555 ''
probe emu-grpc       10.0.2.2 8554 'PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n'
probe ns-ssh         10.0.2.2 22   ''
probe host-veth-ssh  $HOST_IP 22   ''
probe host-eth-ssh   $ETH_IP 22   ''
probe ec2-imds       169.254.169.254 80 'PUT /latest/api/token HTTP/1.0\r\nX-aws-ec2-metadata-token-ttl-seconds: 60\r\n\r\n'
echo "net.dns1=\$(getprop net.dns1)"
echo "ping example.com: \$(ping -c1 -W2 example.com 2>&1 | head -1)"
probe internet-ip    1.1.1.1 80 'HEAD / HTTP/1.0\r\nHost: 1.1.1.1\r\n\r\n'
probe internet-http  example.com 80 'HEAD / HTTP/1.0\r\nHost: example.com\r\n\r\n'
echo "internet-http-ipv4 -> [\$( (printf 'HEAD / HTTP/1.0\r\nHost: example.com\r\n\r\n'; sleep 3) | timeout 6 nc -4 example.com 80 2>&1 | head -1 | tr -d '\r')]"
echo "internet-http-ipv6 -> [\$(printf 'HEAD / HTTP/1.0\r\nHost: example.com\r\n\r\n' | timeout 6 nc -6 -w 3 example.com 80 2>&1 | head -1 | tr -d '\r')]"
GUEST

rm -f "$ANDROID_AVD_HOME"/device.avd/*.lock
ip netns exec "$NS" "$ADB" start-server >/dev/null 2>&1
ip netns exec "$NS" /opt/android-sdk/emulator/emulator -avd device -no-window -no-audio -no-boot-anim -accel on \
  -gpu swiftshader_indirect -cores 4 -memory 4096 -grpc 8554 -grpc-use-token \
  -snapshot clean -no-snapshot-save >/opt/a0a/results/netns-emulator.log 2>&1 &
sleep 3; "$ADB" connect 127.0.0.1:5555 >/dev/null
timeout 120 "$ADB" wait-for-device
end=$(( $(date +%s) + 120 ))
until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "never booted"; cleanup; exit 1; }; sleep 0.5
done
echo "== host listeners (outside the namespace) on emulator ports:"; ss -ltn | grep -cE ':(5554|5555|8554|5037) ' | sed 's/^/  count: /'
echo "== adb over unix socket from host: $("$ADB" shell getprop ro.product.model | tr -d '\r')"
echo "== probes from inside the phone:"
"$ADB" push /opt/a0a/scripts/guest_probe_ns.sh /data/local/tmp/probe.sh >/dev/null 2>&1
"$ADB" shell sh /data/local/tmp/probe.sh
echo "== from the namespace itself (not the phone):"
ip netns exec "$NS" timeout 8 curl -sS -o /dev/null -w '  curl example.com -> %{http_code}\n' http://example.com 2>&1 | head -2
ip netns exec "$NS" timeout 8 curl -sS -o /dev/null -w '  curl 1.1.1.1 -> %{http_code}\n' http://1.1.1.1 2>&1 | head -2
echo "== gRPC screenshot from inside the namespace:"
ip netns exec "$NS" /opt/a0a/venv/bin/python -I - <<'PY'
import glob, sys, time
import grpc
sys.path.insert(0, "/opt/a0a/gen")
import emulator_controller_pb2 as pb, emulator_controller_pb2_grpc as pbg
tok = next(l.split("=", 1)[1].strip() for p in glob.glob("/root/.android/avd/running/pid_*.ini") for l in open(p) if l.startswith("grpc.token="))
stub = pbg.EmulatorControllerStub(grpc.insecure_channel("localhost:8554", options=[("grpc.max_receive_message_length", 64 << 20)]))
t = time.perf_counter()
img = stub.getScreenshot(pb.ImageFormat(format=pb.ImageFormat.RGBA8888), metadata=[("authorization", f"Bearer {tok}")], timeout=30)
print(f"  {img.format.width}x{img.format.height} {len(img.image)} bytes in {(time.perf_counter()-t)*1000:.1f} ms")
PY
echo "== host loopback 8554 (should be refused, emulator is in the namespace):"
timeout 3 bash -c 'echo > /dev/tcp/127.0.0.1/8554' 2>&1 | head -1 || true
cleanup; echo "cleaned up"
