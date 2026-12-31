"""The Android computer driver: computer/v1 on an Android Emulator's touch screen as ``AndroidDriver`` sends it, from
beside the device in its launcher, through the emulator's gRPC API and adb. It needs
``agentenv-framework-protocol[computer,android]`` where it runs."""
from __future__ import annotations

from agentenv_protocol.computer import AndroidGrpcDriver, computer_driver


@computer_driver(name="android",
                 supports=[{"os": {"type": "android", "display": ["surfaceflinger"]}, "arch": ["amd64"]}])
class PhoneDriver(AndroidGrpcDriver):
    pass


if __name__ == "__main__":
    PhoneDriver().serve()
