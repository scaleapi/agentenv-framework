"""S3ObjectStore runs the full ObjectStore conformance suite against moto."""

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from moto import mock_aws

from agent_env.artifact.artifacts.file import FileArtifact
from agent_env.store import S3ObjectStore, set_object_store
from agent_env.store.base import ObjectAlreadyExistsError
from agent_env.store.object_store import UploadedPart
from tst.store import object_conformance

BUCKET = "conformance"


@pytest.fixture
def store():
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=BUCKET)
        yield S3ObjectStore.from_config(bucket=BUCKET, region="us-east-1")


@pytest.mark.parametrize("case", object_conformance.CASES, ids=lambda c: c.__name__)
def test_conformance(case, store):
    case(store, "")


def test_metadata_reports_how_the_stored_bytes_are_encoded(store):
    boto3.client("s3", region_name="us-east-1").put_object(
        Bucket=BUCKET, Key="log.txt", Body=b"\x1f\x8b...", ContentEncoding="gzip"
    )
    assert store.get_object_metadata("log.txt").content_encoding == "gzip"
    assert store.get_object_metadata_at(f"s3://{BUCKET}/log.txt").content_encoding == "gzip"


def test_owns_only_its_own_bucket(store):
    """The explicit-url reads still reach other buckets; ownership is this bucket only."""
    assert store.owns(f"s3://{BUCKET}/k")
    assert not store.owns("s3://another-bucket/k")
    assert not store.owns(f"{BUCKET}/k")


@pytest.mark.parametrize(
    ("operation", "read"),
    [
        ("get_object", lambda s, url, tmp: s.get(url)),
        ("get_object", lambda s, url, tmp: s.open(url)),
        ("head_object", lambda s, url, tmp: s.download_to_file(url, str(tmp / "out.bin"))),
    ],
    ids=["get", "open", "download_to_file"],
)
def test_a_read_error_other_than_a_missing_object_is_not_mapped(operation, read, tmp_path):
    client = boto3.client("s3", region_name="us-east-1")
    stubber = Stubber(client)
    stubber.add_client_error(operation, service_error_code="AccessDenied", http_status_code=403)
    with stubber, pytest.raises(ClientError):
        read(S3ObjectStore(client, BUCKET), f"s3://{BUCKET}/k", tmp_path)


def test_the_client_keeps_a_connection_for_every_default_executor_thread(store):
    assert store._s3.meta.config.max_pool_connections == 32


@pytest.mark.parametrize("url", [f"s3://{BUCKET}", f"s3://{BUCKET}/"])
def test_a_bucket_url_names_no_object(url):
    """Without a HEAD: S3 refuses an empty key as a malformed request, not as a missing object."""
    client = boto3.client("s3", region_name="us-east-1")
    with Stubber(client):  # nothing queued, so any request fails the test
        store = S3ObjectStore(client, BUCKET)
        assert store.get_object_metadata_at(url) is None
        set_object_store(store)
        with pytest.raises(ValueError, match="does not exist"):
            FileArtifact.put_existing(id="bucket-root", description="d", object_url=url.rstrip("/"))


def test_s3_object_store_from_config_builds_adaptive_client(monkeypatch):
    captured: dict = {}

    def _fake_client(service, **kwargs):
        captured["service"] = service
        captured["config"] = kwargs.get("config")
        return object()

    monkeypatch.setattr("agent_env.store.object_store.s3_object_store.boto3.client", _fake_client)
    store = S3ObjectStore.from_config(bucket="my-bucket")

    assert isinstance(store, S3ObjectStore)
    assert store._bucket == "my-bucket"
    assert captured["service"] == "s3"
    assert captured["config"].retries == {"max_attempts": 10, "mode": "adaptive"}


def _send_parts(upload_id, key, parts):
    client = boto3.client("s3", region_name="us-east-1")
    return [
        client.upload_part(Bucket=BUCKET, Key=key, UploadId=upload_id, PartNumber=n, Body=body)["ETag"]
        for n, body in enumerate(parts, start=1)
    ]


def test_a_multipart_upload_assembles_its_parts_in_order(store):
    url = store.object_url("big.zip")
    upload_id = store.start_multipart_upload(url, "application/zip")
    etags = _send_parts(upload_id, "big.zip", [b"a" * 5 * 1024**2, b"tail"])

    assert store.complete_multipart_upload(url, upload_id, etags) == url
    assert store.get_object_metadata("big.zip") == store.get_object_metadata_at(url)
    assert store.get_object_metadata("big.zip").size == 5 * 1024**2 + 4
    assert store.get_object_metadata("big.zip").content_type == "application/zip"


def test_an_unfinished_upload_reports_the_parts_it_holds(store):
    url = store.object_url("big.zip")
    upload_id = store.start_multipart_upload(url)
    assert store.uploaded_parts(url, upload_id) == []
    etags = _send_parts(upload_id, "big.zip", [b"a" * 5 * 1024**2, b"tail"])

    assert store.uploaded_parts(url, upload_id) == [
        UploadedPart(number=1, size=5 * 1024**2, etag=etags[0]), UploadedPart(number=2, size=4, etag=etags[1])
    ]


def test_a_part_url_is_presigned_for_its_upload_and_part(store):
    url = store.object_url("big.zip")
    upload_id = store.start_multipart_upload(url)
    signed = store.signed_upload_part_url(url, upload_id, 7)
    assert signed.startswith("https://") and f"uploadId={upload_id}" in signed and "partNumber=7" in signed
    assert "X-Amz-Signature=" in signed


def test_an_aborted_upload_leaves_no_object(store):
    url = store.object_url("big.zip")
    upload_id = store.start_multipart_upload(url)
    _send_parts(upload_id, "big.zip", [b"a"])
    store.abort_multipart_upload(url, upload_id)

    assert store.get_object_metadata("big.zip") is None
    assert boto3.client("s3", region_name="us-east-1").list_multipart_uploads(Bucket=BUCKET).get("Uploads") is None


def test_a_multipart_upload_is_write_once(store):
    store.put("big.zip", b"already here")
    with pytest.raises(ObjectAlreadyExistsError):
        store.start_multipart_upload(store.object_url("big.zip"))


def test_a_plain_http_endpoint_does_not_presign_parts():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1", endpoint_url="http://localhost:4566")
        assert S3ObjectStore(client, BUCKET).start_multipart_upload(f"s3://{BUCKET}/big.zip") is None
