"""Does the pinned Android emulator boot under KVM in a Modal VM sandbox, and how fast.

Makes the same Modal call as ModalVmSandboxProvider.create_vm (runtime "vm", nested virtualization, the VM's memory
plus 2048 MiB), on an image that bakes the pinned SDK pieces in with setup_sdk.sh, then runs the same scripts as the
other hosts: cold boots, snapshot boots and reloads, and screenshots.

    .venv/bin/python spike/android/modal_spike.py [cold_boots] [snapshot_cycles] [shots]
"""
import pathlib
import sys
import time

import modal

HERE = pathlib.Path(__file__).parent
COLD, SNAPS, SHOTS = (int(a) for a in (sys.argv[1:] + ["10", "10", "30"][len(sys.argv) - 1:])[:3])
VM_MEMORY_MB, HOST_MEMORY_MB, CPU = 4096, 2048, 4

image = (
    modal.Image.from_registry("ubuntu:24.04")
    .apt_install("curl", "python3", "python3-venv", "procps", "iproute2", "util-linux")
    .add_local_dir(HERE, "/opt/a0a/scripts", copy=True, ignore=["modal_spike.py", "__pycache__"])
    .run_commands("mkdir -p /opt/a0a/results && bash /opt/a0a/scripts/setup_sdk.sh")
)


def run(sb, label, script):
    print(f"\n== {label}", flush=True)
    start = time.monotonic()
    proc = sb.exec("bash", "-c", script, timeout=3000)
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    err = proc.stderr.read()
    if code:
        print(f"[exit {code}] {err[-2000:]}", flush=True)
    print(f"-- {label}: {time.monotonic() - start:.0f}s", flush=True)
    return code


def main():
    app = modal.App.lookup("android-emulator-spike", create_if_missing=True)
    t = time.monotonic()
    sb = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=image, cpu=CPU, memory=VM_MEMORY_MB + HOST_MEMORY_MB, timeout=3600,
        runtime="vm", experimental_options={"enable_nested_virt": True})
    print(f"sandbox {sb.object_id} up in {time.monotonic() - t:.0f}s (image build included on first run)", flush=True)
    try:
        run(sb, "host", "nproc; free -m; df -h /; lscpu | grep -E 'Model name|Virtualization|Hypervisor'; "
                        "ls -l /dev/kvm; grep -m1 -o -E 'vmx|svm' /proc/cpuinfo")
        if run(sb, "kvm usable", "test -r /dev/kvm -a -w /dev/kvm && echo yes || { chmod 666 /dev/kvm && echo fixed; }"):
            return
        run(sb, "sizes", "du -sh /opt/android-sdk /opt/a0a/downloads; df -h /")
        if run(sb, "cold boots", f"bash /opt/a0a/scripts/boot_loop.sh {COLD} swiftshader_indirect"):
            return
        run(sb, "snapshots", f"bash /opt/a0a/scripts/snapshot_test.sh {SNAPS} swiftshader_indirect")
        run(sb, "screenshots", f"bash /opt/a0a/scripts/shot_test.sh {SHOTS} swiftshader_indirect")
        run(sb, "end", "free -m; df -h /; du -sh /opt/android-home/avd/device.avd")
    finally:
        sb.terminate()
        print("\nsandbox terminated", flush=True)


if __name__ == "__main__":
    main()
