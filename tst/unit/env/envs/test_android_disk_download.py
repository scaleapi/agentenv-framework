"""The android disk's downloads (tst/integration/computer/android_disk.py) outlast a host that fails for a while."""

import hashlib
import importlib.util
import io
import urllib.error
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[3] / "integration" / "computer" / "android_disk.py"
_spec = importlib.util.spec_from_file_location("android_disk_under_test", _PATH)
android_disk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(android_disk)

BODY = b"a library's package"
SHA256 = hashlib.sha256(BODY).hexdigest()


@pytest.fixture
def host(monkeypatch):
    """A host that answers each request with the next status of ``statuses``, then 200; its URL and what it saw."""
    statuses, seen, waits = [], [], []

    def urlopen(url, timeout):
        status = statuses.pop(0) if statuses else 200
        seen.append(status)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "refused", None, None)
        return io.BytesIO(BODY)

    monkeypatch.setattr(android_disk.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(android_disk.time, "sleep", waits.append)
    return "https://packages.invalid/pool/lib.deb", statuses, seen, waits


def test_a_download_whose_host_fails_at_first_is_tried_again_until_it_is_served(host, tmp_path):
    url, statuses, seen, waits = host
    statuses[:] = [500, 503, 429]

    path = android_disk._download(url, SHA256, tmp_path)

    assert path.read_bytes() == BODY
    assert seen == [500, 503, 429, 200]
    assert waits == list(android_disk.RETRY_WAITS[:3])


def test_a_download_whose_host_keeps_failing_raises_its_last_answer(host, tmp_path):
    url, statuses, seen, waits = host
    statuses[:] = [500] * (len(android_disk.RETRY_WAITS) + 1)

    with pytest.raises(urllib.error.HTTPError) as raised:
        android_disk._download(url, SHA256, tmp_path)

    assert raised.value.code == 500
    assert len(seen) == len(android_disk.RETRY_WAITS) + 1
    assert not list(tmp_path.glob("*.deb"))


def test_a_download_the_host_refuses_is_not_tried_again(host, tmp_path):
    url, statuses, seen, waits = host
    statuses[:] = [404]

    with pytest.raises(urllib.error.HTTPError):
        android_disk._download(url, SHA256, tmp_path)

    assert seen == [404] and waits == []


def test_a_download_whose_bytes_are_not_the_pinned_ones_is_not_tried_again(host, tmp_path):
    url, statuses, seen, waits = host

    with pytest.raises(RuntimeError, match="not the pinned"):
        android_disk._download(url, "0" * 64, tmp_path)

    assert seen == [200] and waits == []
