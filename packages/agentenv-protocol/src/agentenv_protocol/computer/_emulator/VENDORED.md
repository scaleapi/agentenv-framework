# Vendored Android Emulator gRPC API

`emulator_controller.proto` is the Android Emulator's gRPC API, unchanged, from `emulator/lib/` in the emulator 37.3.10
(build 16970787) Linux download: `https://dl.google.com/android/repository/emulator-linux_x64-16970787.zip`, 350,068,887
bytes, sha1 `5f7314368fc6c05c937f6991bb4106214dc389e7` (as Google's manifest lists it), sha256
`a4405349d8a9c52136ab7861e5331dc40e85574bd91cb8889a298a2ff4c52e26`. The emulator is Apache-2.0; `LICENSE` beside this
file is the download's `emulator/LICENSE`. A unit test checks the proto's sha256 against the table below.

`emulator_controller_pb2.py` and `emulator_controller_pb2_grpc.py` are generated from it with grpcio-tools 1.76.0, from
`packages/agentenv-protocol`:

    uvx --from grpcio-tools==1.76.0 python -m grpc_tools.protoc -I src --python_out=src --grpc_python_out=src \
        src/agentenv_protocol/computer/_emulator/emulator_controller.proto

grpcio-tools 1.76.0's code needs protobuf 6.31.1 and grpcio 1.76.0 or later, what the `android` extra asks for; a later
grpcio-tools would need protobuf 7. When the emulator pin moves, copy the new proto, update the table, and regenerate;
never edit the generated modules.

| File | Upstream sha256 |
| --- | --- |
| `emulator_controller.proto` | `9a4b0f704b0d4cdda652f89fbd50bb3d54da3d46ec8efe6e8b2a2a135ef10e69` |
