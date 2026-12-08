"""Time N screenshots per method: emulator gRPC getScreenshot (PNG / raw RGBA, full and 720x1600, with and without MMAP) and adb screencap."""
import glob
import os
import statistics
import subprocess
import sys
import time

import grpc

sys.path.insert(0, "/opt/a0a/gen")
import emulator_controller_pb2 as pb  # noqa: E402
import emulator_controller_pb2_grpc as pbg  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
WARMUP = 5
ADB = "/opt/android-sdk/platform-tools/adb"
OUT = "/opt/a0a/results/shots"
os.makedirs(OUT, exist_ok=True)


def token():
    homes = [os.environ.get("XDG_RUNTIME_DIR", ""), os.path.expanduser("~/.android"), "/opt/android-home"]
    for path in [p for h in homes if h for p in glob.glob(f"{h}/avd/running/pid_*.ini")]:
        for line in open(path):
            if line.startswith("grpc.token="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("no grpc.token in any avd/running discovery file")


def summary(name, times_ms, nbytes, dims):
    q = statistics.quantiles(times_ms, n=20, method="inclusive")
    print(f"{name:34s} n={len(times_ms)} p50={statistics.median(times_ms):7.1f} ms "
          f"p95={q[18]:7.1f} ms max={max(times_ms):7.1f} ms  {dims}  {nbytes/1e6:.2f} MB", flush=True)


def bench(name, shoot, save_as):
    for _ in range(WARMUP):
        shoot()
    times = []
    for _ in range(N):
        t = time.perf_counter()
        data, dims = shoot()
        times.append((time.perf_counter() - t) * 1000)
    if data:
        open(f"{OUT}/{save_as}", "wb").write(data)
    summary(name, times, len(data) if data else 0, dims)


stub = pbg.EmulatorControllerStub(grpc.insecure_channel(
    "localhost:8554", options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)]))
auth = [("authorization", f"Bearer {token()}")]

# Without the token the call must be refused.
try:
    stub.getScreenshot(pb.ImageFormat(format=pb.ImageFormat.PNG), timeout=10)
    print("NO-TOKEN CALL: ACCEPTED (bad)")
except grpc.RpcError as e:
    print(f"NO-TOKEN CALL: refused with {e.code().name}")


def grpc_shot(fmt, w=0, h=0, mmap=None):
    def shoot():
        req = pb.ImageFormat(format=fmt, width=w, height=h)
        if mmap:
            req.transport.channel = pb.ImageTransport.MMAP
            req.transport.handle = f"file://{mmap}"
        img = stub.getScreenshot(req, metadata=auth, timeout=30)
        dims = f"{img.format.width}x{img.format.height}"
        data = open(mmap, "rb").read() if mmap else img.image
        return data, dims
    return shoot


for label, w, h in (("1080x2400", 0, 0), ("720x1600", 720, 1600)):
    bench(f"grpc PNG {label}", grpc_shot(pb.ImageFormat.PNG, w, h), f"grpc-{label}.png")
    bench(f"grpc RGBA8888 {label}", grpc_shot(pb.ImageFormat.RGBA8888, w, h), f"grpc-{label}.rgba")
    frame = f"/dev/shm/a0a-frame-{label}"
    with open(frame, "wb") as f:
        f.truncate((w or 1080) * (h or 2400) * 4)
    try:
        bench(f"grpc RGBA8888 MMAP {label}", grpc_shot(pb.ImageFormat.RGBA8888, w, h, frame), f"grpc-mmap-{label}.rgba")
    except grpc.RpcError as e:
        print(f"grpc RGBA8888 MMAP {label}: FAILED {e.code().name} {e.details()}")


def adb_shot(args):
    def shoot():
        data = subprocess.run([ADB, "exec-out", "screencap", *args], check=True, capture_output=True, timeout=60).stdout
        return data, "1080x2400"
    return shoot


bench("adb screencap -p (PNG)", adb_shot(["-p"]), "adb.png")
bench("adb screencap (raw)", adb_shot([]), "adb.raw")
