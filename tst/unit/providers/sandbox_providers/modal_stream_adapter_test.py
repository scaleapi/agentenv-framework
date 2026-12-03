"""A collect from a Modal sandbox streams the file instead of reading its whole base64 into memory, which runs
the worker out of memory on a multi-GB artifact."""
import base64

import pytest
from agent_env.providers.sandbox_providers.modal_sandbox import _ModalProcessAdapter
from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep


class _Read:
    """Modal's `.read` method, whose `.aio` reads the whole stream."""

    def __init__(self, stream):
        self._stream = stream

    async def aio(self):
        self._stream.whole_reads += 1
        return b"".join(self._stream.chunks)


class _ModalStream:
    """Modal's StreamReader: async-iterable by chunk, and `read.aio()` for all of it."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.whole_reads = 0
        self.read = _Read(self)

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class _Wait:
    async def aio(self):
        return 0


class _ModalProcess:
    def __init__(self, stdout_chunks):
        self.stdout = _ModalStream(stdout_chunks)
        self.stderr = _ModalStream([])
        self.wait = _Wait()


class _Sandbox:
    mode = "container"

    def __init__(self, process, src_size):
        self.process, self._src = process, src_size

    async def exec(self, *args):
        return _ModalProcessAdapter(self.process)

    async def exec_with_output(self, *args):
        return 0, f"81a4:{self._src}\n", ""


@pytest.mark.asyncio
async def test_adapter_yields_modal_chunks_as_they_arrive():
    stream = _ModalStream([b"ab", b"cd"])
    adapter = _ModalProcessAdapter(_ModalProcess([])).stdout
    adapter._stream = stream

    assert [chunk async for chunk in adapter] == [b"ab", b"cd"]
    assert stream.whole_reads == 0


@pytest.mark.asyncio
async def test_collect_streams_a_modal_file_without_reading_it_whole():
    src = bytes(range(256)) * 40
    encoded = base64.encodebytes(src)  # 76-column wrapped, like `base64 < file`
    chunks = [encoded[i:i + 1000] for i in range(0, len(encoded), 1000)]  # not 4-char aligned
    process = _ModalProcess(chunks)

    class _Store:
        def put_object_file(self, **kw):
            with open(kw["file_path"], "rb") as fh:
                assert fh.read() == src
            return "s3://bucket/ok"

    step = CollectArtifactsTaskStep(id="collect", version=None)
    out = await step._collect_file(_Sandbox(process, len(src)), None, "/tmp/out/task.zip", "task.zip",
                                   _Store(), "uid", 1, "application/zip")

    assert out == "s3://bucket/ok"
    assert process.stdout.whole_reads == 0
