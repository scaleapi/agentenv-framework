"""An Android driver's backend over the Android Emulator's gRPC API.

It reaches gRPC at ``AGENTENV_EMULATOR_GRPC`` with the emulator's ``-grpc-use-token`` token in
``AGENTENV_EMULATOR_GRPC_TOKEN``, kept out of the settings, which the card reports."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import grpc
from google.protobuf import empty_pb2

from ._android_backend import NoNewFrame, Shot, Status
from ._emulator import emulator_controller_pb2 as pb
from .errors import ComputerError, DeliveryFailed, DeviceUnavailable

if TYPE_CHECKING:
    from ._emulator.emulator_controller_pb2_grpc import EmulatorControllerStub

GRPC_ENV = "AGENTENV_EMULATOR_GRPC"
GRPC_TOKEN_ENV = "AGENTENV_EMULATOR_GRPC_TOKEN"
DEFAULT_GRPC = "127.0.0.1:8554"
#: A raw 1080x2400 frame is over gRPC's default 4 MB limit.
MAX_MESSAGE_BYTES = 32 << 20
CALL_TIMEOUT_S = 10.0
#: Degrees in one quarter turn: the physical model's rotation is in degrees about each axis.
DEGREES_PER_TURN = 90


class GrpcBackend:
    """The emulator's gRPC API, on a channel opened on first use."""

    def __init__(self) -> None:
        self._address = os.environ.get(GRPC_ENV) or DEFAULT_GRPC
        token = os.environ.get(GRPC_TOKEN_ENV)
        self._metadata = (("authorization", f"Bearer {token}"),) if token else ()
        self._stub: EmulatorControllerStub | None = None

    async def _call(self, rpc: str, request: Any, failure: type[ComputerError] = DeviceUnavailable) -> Any:
        """One call to the emulator; a failed one raises ``failure``: an input's DeliveryFailed, since it may have
        reached the device."""
        if self._stub is None:
            # Here, not at module top: the generated stubs read grpc.__version__ on import, which _declare's stub
            # grpc lacks.
            from ._emulator.emulator_controller_pb2_grpc import EmulatorControllerStub

            options = [("grpc.max_receive_message_length", MAX_MESSAGE_BYTES)]
            self._stub = EmulatorControllerStub(grpc.aio.insecure_channel(self._address, options=options))
        try:
            return await getattr(self._stub, rpc)(request, metadata=self._metadata, timeout=CALL_TIMEOUT_S)
        except grpc.aio.AioRpcError as e:
            if rpc == "getScreenshot" and e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                raise NoNewFrame from None
            raise failure(f"the emulator's {rpc} failed: {e.code().name}: {e.details()}") from None

    async def screenshot(self, width: int = 0, height: int = 0, png: bool = False) -> Shot:
        fmt = pb.ImageFormat.PNG if png else pb.ImageFormat.RGB888
        shot = await self._call("getScreenshot", pb.ImageFormat(format=fmt, width=width, height=height))
        return Shot(shot.format.width, shot.format.height, "png" if shot.format.format == pb.ImageFormat.PNG else "rgb",
                    shot.image, turns=shot.format.rotation.rotation,
                    taken_us=shot.timestampUs)

    async def touch(self, x: int, y: int, pressure: int) -> None:
        touch = pb.Touch(x=x, y=y, identifier=0, pressure=pressure)
        await self._call("sendTouch", pb.TouchEvent(touches=[touch]), DeliveryFailed)

    async def turn(self, turns: int) -> None:
        # Its physical model, the phone's sensors: frames turn with it, and Android with them when auto-rotate is on.
        value = pb.ParameterValue(data=[0, 0, DEGREES_PER_TURN * turns])
        await self._call("setPhysicalModel", pb.PhysicalModelValue(target=pb.PhysicalModelValue.ROTATION, value=value),
                         DeliveryFailed)

    async def key(self, key: str, down: bool) -> None:
        event = pb.KeyboardEvent.keydown if down else pb.KeyboardEvent.keyup
        await self._call("sendKey", pb.KeyboardEvent(key=key, eventType=event), DeliveryFailed)

    async def status(self) -> Status:
        status = await self._call("getStatus", empty_pb2.Empty())
        return Status(status.version, status.booted,
                      {entry.key: entry.value for entry in status.hardwareConfig.entry})

