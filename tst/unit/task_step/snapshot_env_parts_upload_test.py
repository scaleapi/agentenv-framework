"""snapshot_env hands a service that takes parts grants a multipart upload to fill with its bundle, assembles
the object from what the service reports, and registers it there; every other export leaves no upload open."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import boto3
import httpx
import pytest
from agentenv_protocol import DATA_OBJECTS_EXTENSION_URI, TRANSFERS_EXTENSION_URI, uploaded_object_part
from agentenv_protocol.transfers import Uploaded, part_ranges
from botocore.exceptions import ClientError
from moto import mock_aws

from agent_env.a2a_agent.object_transfer import ObjectLimits
from agent_env.artifact import EnvironmentUniverseArtifact
from agent_env.config import set_object_store
from agent_env.store import S3ObjectStore
from agent_env.task_step.task_steps import snapshot_env as snapshot_mod
from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep
from tst.unit.task_step.test_snapshot_env import _CARD, _FakeMultiEnv, _card, _carded
from tst.util.granting_object_store import GrantingObjectStore

_BUCKET = "snapshots"
_PARTS = {"uri": TRANSFERS_EXTENSION_URI, "params": {"write": ["http-post-policy", "http-put", "http-put-parts"]}}
_ONE_PUT = {"uri": TRANSFERS_EXTENSION_URI, "params": {"write": ["http-put"]}}
_DATA_OBJECTS = {"uri": DATA_OBJECTS_EXTENSION_URI}
_PART_BYTES = 5 * 1024**2  # the least S3 takes for a part that isn't the last
_MAX_BYTES = 6 * 1024**3
_BUNDLE = b"PK\x03\x04" + b"b" * _PART_BYTES


def _s3():
    return boto3.client("s3", region_name="us-east-1")


def _open_uploads() -> list:
    return _s3().list_multipart_uploads(Bucket=_BUCKET).get("Uploads", [])


@pytest.fixture
def store(local_stores, monkeypatch):
    monkeypatch.setattr(snapshot_mod, "_PART_BYTES", _PART_BYTES)
    monkeypatch.setattr(snapshot_mod, "ENV_SNAPSHOT_LIMITS", ObjectLimits(1, _MAX_BYTES, _MAX_BYTES))
    with mock_aws():
        _s3().create_bucket(Bucket=_BUCKET)
        s3 = S3ObjectStore.from_config(bucket=_BUCKET, region="us-east-1")
        set_object_store(s3)
        yield s3


@pytest.fixture
def pushes(monkeypatch):
    pushed: list[str] = []

    async def push(base_url, card, timeout_seconds, headers):
        pushed.append(base_url)

    monkeypatch.setattr(snapshot_mod, "_push_s3_credentials", push)
    return pushed


async def _record(*extensions: dict, sandbox_type: str | None = "local"):
    return dataclasses.replace(_carded(await _card({"mcp-gdrive": list(extensions)})), sandbox_type=sandbox_type)


def _serve(monkeypatch, answer) -> list[dict]:
    """Answer data/get with ``answer(params)``, recording the params of every call."""
    sent, real = [], httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        sent.append(params)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, **answer(params)})

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handle)))
    return sent


def _uploading(*, reported: int = len(_BUNDLE)):
    """A service that sends its bundle to the part URLs it is handed, and says it sent ``reported`` bytes."""

    def answer(params):
        write = params["write_object"]["write"]
        for url, (offset, length) in zip(write["urls"], part_ranges(len(_BUNDLE), write["part_bytes"])):
            signed, query = urlsplit(url), parse_qs(urlsplit(url).query)
            _s3().upload_part(
                Bucket=_BUCKET, Key=_key(signed.path), UploadId=query["uploadId"][0],
                PartNumber=int(query["partNumber"][0]), Body=_BUNDLE[offset:offset + length],
            )
        part = uploaded_object_part(Uploaded(size_bytes=reported), name="gdrive.zip", mime_type="application/zip")
        return {"result": {"parts": [part.model_dump(mode="json", exclude_none=True)]}}

    return answer


def _key(path: str) -> str:
    return unquote(path.lstrip("/")).removeprefix(f"{_BUCKET}/")


def _data(params):
    return {"result": {"parts": [{"kind": "data", "data": {"rows": 1}}]}}


async def _snapshot(record, snapshot_id: str = "snap"):
    return await SnapshotEnvTaskStep.snapshot_env_state(
        env=_FakeMultiEnv(["gdrive"]), gateway_url="https://gw-1", snapshot_id=snapshot_id, deployed=record)


@pytest.mark.asyncio
async def test_a_service_taking_parts_fills_an_upload_of_its_own_and_is_registered_there(store, pushes, monkeypatch):
    sent = _serve(monkeypatch, _uploading())

    result = await _snapshot(await _record(_PARTS, _DATA_OBJECTS))

    (params,) = sent
    assert list(params) == ["write_object"]
    grant = params["write_object"]
    assert grant["max_bytes"] == _MAX_BYTES > store.max_single_upload_bytes
    assert pushes == [_CARD]
    (bundle,) = EnvironmentUniverseArtifact.get(result.environment_universe_artifact_id).get_file_artifacts().values()
    assert bundle.object_url == store.object_url(_key(urlsplit(grant["write"]["urls"][0]).path))
    assert bundle.object_url.startswith(f"s3://{_BUCKET}/agentenv-snapshots/")
    assert (bundle.filename, bundle.content_type) == ("gdrive.zip", "application/zip")
    assert store.get(bundle.object_url) == _BUNDLE
    assert _open_uploads() == []


@pytest.mark.asyncio
async def test_each_export_gets_an_object_of_its_own(store, pushes, monkeypatch):
    sent = _serve(monkeypatch, _uploading())
    record = await _record(_PARTS)

    await _snapshot(record)
    await _snapshot(record)

    first, second = (urlsplit(params["write_object"]["write"]["urls"][0]).path for params in sent)
    assert first != second


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [len(_BUNDLE) - 1, len(_BUNDLE) + 1, 1, _MAX_BYTES + 1, 10**18])
async def test_an_upload_other_than_reported_fails_the_service_and_leaves_no_object(store, pushes, monkeypatch, reported):
    _serve(monkeypatch, _uploading(reported=reported))

    with pytest.raises(RuntimeError, match=r"1/1 services were not exported.*gdrive"):
        await _snapshot(await _record(_PARTS))

    assert store.list("agentenv-snapshots/") == []
    assert _open_uploads() == []


@pytest.mark.asyncio
async def test_the_grant_expires_with_the_credentials_that_sign_it(store, pushes, monkeypatch):
    expiry = datetime.now(UTC) + timedelta(minutes=5)
    monkeypatch.setattr(store, "_signing_credentials", lambda: SimpleNamespace(temporary=True, expiry=expiry))
    sent = _serve(monkeypatch, _uploading())

    await _snapshot(await _record(_PARTS))

    assert datetime.fromisoformat(sent[0]["write_object"]["write"]["expires_at"]) == expiry


@pytest.mark.asyncio
async def test_the_grant_ends_with_the_first_credentials_when_they_are_renewed_while_signing(store, pushes, monkeypatch):
    first = datetime.now(UTC) + timedelta(minutes=5)
    signing, sign = SimpleNamespace(temporary=True, expiry=first), store.signed_upload_part_url

    def sign_then_renew(*args):
        url = sign(*args)
        signing.expiry = first + timedelta(hours=1)
        return url

    monkeypatch.setattr(store, "_signing_credentials", lambda: signing)
    monkeypatch.setattr(store, "signed_upload_part_url", sign_then_renew)
    sent = _serve(monkeypatch, _uploading())

    await _snapshot(await _record(_PARTS))

    assert datetime.fromisoformat(sent[0]["write_object"]["write"]["expires_at"]) == first


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", ["uploaded_parts", "complete_multipart_upload"])
async def test_a_store_that_refuses_to_finish_fails_the_service_without_its_own_error(
    store, pushes, monkeypatch, refused
):
    answer = _uploading()

    def upload_then_refuse(params):
        def deny(*args):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "User: arn:aws:sts::1:role"}}, refused)

        monkeypatch.setattr(store, refused, deny)
        return answer(params)

    _serve(monkeypatch, upload_then_refuse)

    with pytest.raises(RuntimeError, match=r"1/1 services were not exported.*could not be completed") as failed:
        await _snapshot(await _record(_PARTS))

    assert "arn:aws" not in str(failed.value)
    assert _open_uploads() == []


@pytest.mark.asyncio
async def test_a_service_that_leaves_the_upload_unused_is_exported_as_before(store, pushes, monkeypatch, tmp_path):
    _serve(monkeypatch, _data)

    out = tmp_path / "export-tmp"
    suffix = await SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(out), 30, await _record(_PARTS))

    assert (suffix, json.loads(out.read_text())) == (".json", {"rows": 1})
    assert _open_uploads() == []


@pytest.mark.asyncio
async def test_a_service_that_fails_under_the_upload_is_asked_again_without_it(store, pushes, monkeypatch, tmp_path):
    def answer(params):
        return {"error": {"code": -32000, "message": "store unreachable"}} if "write_object" in params else _data(params)

    sent = _serve(monkeypatch, answer)

    suffix = await SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(tmp_path / "out"), 30, await _record(_PARTS))

    assert suffix == ".json"
    assert [list(params) for params in sent] == [["write_object"], []]
    assert _open_uploads() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "asked"), [(413, [["write_object"], []]), (500, [["write_object"]])])
async def test_only_a_request_too_large_for_a_server_on_the_way_is_sent_again_without_the_upload(
    store, pushes, monkeypatch, tmp_path, status, asked
):
    sent, real = [], httpx.AsyncClient

    def handle(request):
        params = json.loads(request.content)["params"]
        sent.append(list(params))
        if "write_object" in params:
            return httpx.Response(status)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, **_data(params)})

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handle)))
    export = SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(tmp_path / "out"), 30, await _record(_PARTS))

    if status == 413:
        assert await export == ".json"
    else:
        with pytest.raises(httpx.HTTPStatusError):
            await export

    assert sent == asked
    assert _open_uploads() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", ["start_multipart_upload", "uploaded_parts", "signed_upload_part_url"])
async def test_a_store_that_cannot_finish_an_upload_in_parts_is_found_out_before_the_export(
    store, pushes, monkeypatch, tmp_path, refused
):
    def deny(*args):
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, refused)

    monkeypatch.setattr(store, refused, deny)
    sent = _serve(monkeypatch, _data)

    suffix = await SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(tmp_path / "out"), 30, await _record(_PARTS))

    assert suffix == ".json"
    assert "write_object" not in sent[0]
    assert pushes == [_CARD]
    assert _open_uploads() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("extensions", "sandbox_type", "offered"), [
    ([_DATA_OBJECTS], "local", ["write_namespace"]),
    ([_ONE_PUT, _DATA_OBJECTS], "local", ["write_namespace"]),
    ([_PARTS, _DATA_OBJECTS], "local", ["write_namespace"]),
    ([_PARTS, _DATA_OBJECTS], "modal", []),
], ids=["transfers-not-declared", "parts-not-declared", "store-presigns-no-parts", "grants-do-not-reach-the-sandbox"])
async def test_otherwise_the_export_is_offered_as_before(
    local_stores, tmp_path, pushes, monkeypatch, extensions, sandbox_type, offered
):
    set_object_store(GrantingObjectStore(str(tmp_path / "objects")))
    sent = _serve(monkeypatch, _data)

    await SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(tmp_path / "out"), 30, await _record(*extensions, sandbox_type=sandbox_type))

    assert [list(params) for params in sent] == [offered]


@pytest.mark.asyncio
@pytest.mark.parametrize(("at", "objects"), [("uploaded_parts", 0), ("complete_multipart_upload", 1)])
async def test_an_export_cancelled_midway_leaves_no_upload_open(store, pushes, monkeypatch, tmp_path, at, objects):
    reached, release, real = threading.Event(), threading.Event(), getattr(store, at)

    def held(*args):
        reached.set()
        release.wait(5)
        return real(*args)

    monkeypatch.setattr(store, at, held)
    _serve(monkeypatch, _uploading())
    export = asyncio.ensure_future(SnapshotEnvTaskStep._export_environment_to_file(
        "https://gw-1", "gdrive", str(tmp_path / "out"), 30, await _record(_PARTS)))
    assert await asyncio.to_thread(reached.wait, 5)
    export.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await export

    assert _open_uploads() == []
    assert len(store.list("agentenv-snapshots/")) == objects
