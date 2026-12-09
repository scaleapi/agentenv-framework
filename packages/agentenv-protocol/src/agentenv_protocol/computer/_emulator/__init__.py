"""The Android Emulator's gRPC API, generated from ``emulator_controller.proto`` as the pinned emulator ships it
(emulator 37.3.10, build 16970787, ``emulator/lib/emulator_controller.proto``), with grpcio-tools 1.76.0:

    python -m grpc_tools.protoc -I src --python_out=src --pyi_out=src --grpc_python_out=src \\
        src/agentenv_protocol/computer/_emulator/emulator_controller.proto

grpcio-tools 1.76.0's code needs protobuf 6.31.1 or later and grpcio 1.76.0 or later at run time, what the ``android``
extra asks for; a later grpcio-tools would need protobuf 7. Regenerate, never edit, when the emulator pin moves."""
