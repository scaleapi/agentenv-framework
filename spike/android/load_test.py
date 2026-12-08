"""run K emulators at once from the clean snapshot; measure boot, CPU, memory, and screenshot latency while idle and busy."""
import glob
import os
import statistics
import subprocess
import sys
import threading
import time

import grpc

sys.path.insert(0, "/opt/a0a/gen")
import emulator_controller_pb2 as pb  # noqa: E402
import emulator_controller_pb2_grpc as pbg  # noqa: E402

SDK = "/opt/android-sdk"
ADB = f"{SDK}/platform-tools/adb"
ENV = dict(os.environ, ANDROID_SDK_ROOT=SDK, ANDROID_USER_HOME="/opt/android-home",
           ANDROID_AVD_HOME="/opt/android-home/avd", ADB_VENDOR_KEYS="/opt/android-home/adbkey")
HZ = os.sysconf("SC_CLK_TCK")
WINDOW = 30


def adb(serial, *args, check=False):
    return subprocess.run([ADB, "-s", serial, *args], env=ENV, capture_output=True, text=True, timeout=60, check=check)


def booted(serial):
    try:
        return adb(serial, "shell", "getprop", "sys.boot_completed").stdout.strip() == "1"
    except subprocess.TimeoutExpired:
        return False


def cpu_ticks(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12])


def rss_mb(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0


def host_busy():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v) - v[3] - v[4], sum(v)


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024


def tokens():
    out = {}
    for path in glob.glob("/root/.android/avd/running/pid_*.ini"):
        kv = dict(line.strip().split("=", 1) for line in open(path) if "=" in line)
        if "grpc.port" in kv and "grpc.token" in kv:
            out[int(kv["grpc.port"])] = kv["grpc.token"]
    return out


def measure(pids, label):
    t0 = {p: cpu_ticks(p) for p in pids}
    b0, a0 = host_busy()
    time.sleep(WINDOW)
    per = [(cpu_ticks(p) - t0[p]) / HZ / WINDOW for p in pids]
    b1, a1 = host_busy()
    print(f"  {label}: per-emulator CPU cores p50={statistics.median(per):.2f} max={max(per):.2f}; "
          f"host CPU {100 * (b1 - b0) / (a1 - a0):.0f}% of 16 vCPU; "
          f"RSS/emulator p50={statistics.median(rss_mb(p) for p in pids):.0f} MB; "
          f"host MemAvailable {mem_available_gb():.1f} GB", flush=True)


def shots(port, token, n=20):
    stub = pbg.EmulatorControllerStub(grpc.insecure_channel(
        f"localhost:{port}", options=[("grpc.max_receive_message_length", 64 << 20)]))
    md = [("authorization", f"Bearer {token}")]
    stub.getScreenshot(pb.ImageFormat(format=pb.ImageFormat.RGBA8888), metadata=md, timeout=30)
    out = []
    for _ in range(n):
        t = time.perf_counter()
        stub.getScreenshot(pb.ImageFormat(format=pb.ImageFormat.RGBA8888), metadata=md, timeout=30)
        out.append((time.perf_counter() - t) * 1000)
    return out


def busy_loop(serial, stop):
    adb(serial, "shell", "am", "start", "-a", "android.settings.SETTINGS")
    while not stop.is_set():
        adb(serial, "shell", "input", "swipe", "540", "1800", "540", "600", "200")
        adb(serial, "shell", "input", "swipe", "540", "600", "540", "1800", "200")


def run(k):
    print(f"== K={k}", flush=True)
    for f in glob.glob("/opt/android-home/avd/device.avd/*.lock"):
        os.remove(f)
    procs, serials, ports = [], [], []
    t0 = time.time()
    for i in range(k):
        console, grpc_port = 5554 + 2 * i, 8554 + i
        cmd = [f"{SDK}/emulator/emulator", "-avd", "device", "-read-only", "-no-window", "-no-audio", "-no-boot-anim",
               "-accel", "on", "-gpu", "swiftshader_indirect", "-cores", "4", "-memory", "4096",
               "-port", str(console), "-grpc", str(grpc_port), "-grpc-use-token",
               "-snapshot", "clean", "-no-snapshot-save"]
        procs.append(subprocess.Popen(cmd, env=ENV, stdout=open(f"/opt/a0a/results/load-{k}-{i}.log", "w"),
                                      stderr=subprocess.STDOUT))
        serials.append(f"emulator-{console}")
        ports.append(grpc_port)
    ready = {}
    while len(ready) < k and time.time() - t0 < 300:
        for s in serials:
            if s not in ready and booted(s):
                ready[s] = time.time() - t0
        time.sleep(0.5)
    if len(ready) < k:
        print(f"  only {len(ready)}/{k} booted within 300 s", flush=True)
    else:
        print(f"  all {k} ready: first {min(ready.values()):.1f}s, last {max(ready.values()):.1f}s", flush=True)
    qemu = [int(p) for p in subprocess.run(["pgrep", "-f", "qemu-system"], capture_output=True, text=True).stdout.split()]
    time.sleep(5)
    measure(qemu, "idle")
    tok = tokens()
    lat = [x for p in ports if p in tok for x in shots(p, tok[p])]
    print(f"  idle screenshot RGBA 1080x2400: p50={statistics.median(lat):.1f} ms "
          f"p95={statistics.quantiles(lat, n=20)[18]:.1f} ms", flush=True)
    stop = threading.Event()
    workers = [threading.Thread(target=busy_loop, args=(s, stop), daemon=True) for s in ready]
    for w in workers:
        w.start()
    time.sleep(3)
    measure(qemu, "busy (scrolling Settings)")
    lat = [x for p in ports if p in tok for x in shots(p, tok[p])]
    print(f"  busy screenshot RGBA 1080x2400: p50={statistics.median(lat):.1f} ms "
          f"p95={statistics.quantiles(lat, n=20)[18]:.1f} ms", flush=True)
    stop.set()
    for w in workers:
        w.join(timeout=10)
    for s in serials:
        adb(s, "emu", "kill")
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    time.sleep(5)


subprocess.run([ADB, "start-server"], env=ENV, capture_output=True)
print(f"host: {os.cpu_count()} vCPU, MemAvailable {mem_available_gb():.1f} GB", flush=True)
for k in map(int, sys.argv[1:] or ["1", "2", "4", "6"]):
    if k > 1 and mem_available_gb() < 4.5 * k:
        print(f"== K={k}: skipped, only {mem_available_gb():.1f} GB available", flush=True)
        continue
    run(k)
