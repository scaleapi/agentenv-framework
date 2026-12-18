"""The android disk's downloads against a loopback server playing scripted answers: a 5xx, a dropped connection and a
body cut short are tried again after doubling waits, and a 4xx or a sha256 mismatch fails at once."""

import hashlib
import http.server
import socket
import threading
import types
import urllib.error

import pytest

from tst.integration.computer import android_disk

BODY = bytes(range(256)) * 8192
SHA256 = hashlib.sha256(BODY).hexdigest()


class _Scripted(http.server.BaseHTTPRequestHandler):
    answers: list = []
    served: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        answer = self.answers.pop(0) if self.answers else "file"
        self.served.append(answer)
        if isinstance(answer, int):
            self.send_response(answer)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = BODY[::-1] if answer == "other bytes" else BODY
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if answer == "cut short":
            self.wfile.write(body[: len(body) // 3])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
        else:
            self.wfile.write(body)


@pytest.fixture
def server():
    _Scripted.answers, _Scripted.served = [], []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Scripted)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/pool/main/x"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr(android_disk, "time", types.SimpleNamespace(sleep=slept.append))
    return slept


@pytest.mark.parametrize("answers, expected_waits", [
    ([502, 500], [5, 10]),
    (["cut short"], [5]),
    (["cut short", 503, "cut short"], [5, 10, 20]),
])
def test_a_server_error_or_a_body_cut_short_is_tried_again(server, waits, tmp_path, answers, expected_waits):
    _Scripted.answers = list(answers)

    path = android_disk._download(f"{server}/lib.deb", SHA256, tmp_path)

    assert path.read_bytes() == BODY
    assert _Scripted.served == [*answers, "file"]
    assert waits == expected_waits
    assert not list(tmp_path.glob("*.part"))


def test_the_last_try_s_error_is_raised(server, waits, tmp_path):
    _Scripted.answers = ["cut short", 502, 502, "cut short"]

    with pytest.raises(ConnectionError, match="short of its Content-Length"):
        android_disk._download(f"{server}/lib.deb", SHA256, tmp_path)

    assert len(_Scripted.served) == android_disk.DOWNLOAD_TRIES
    assert waits == [5, 10, 20]


def test_a_client_error_fails_at_once(server, waits, tmp_path):
    _Scripted.answers = [404]

    with pytest.raises(urllib.error.HTTPError) as raised:
        android_disk._download(f"{server}/lib.deb", SHA256, tmp_path)

    assert raised.value.code == 404
    assert _Scripted.served == [404]
    assert waits == []


def test_other_bytes_fail_at_once_and_leave_no_part(server, waits, tmp_path):
    _Scripted.answers = [502, "other bytes"]

    with pytest.raises(RuntimeError, match="not the pinned"):
        android_disk._download(f"{server}/lib.deb", SHA256, tmp_path)

    assert _Scripted.served == [502, "other bytes"]
    assert waits == [5]
    assert not list(tmp_path.glob("*.part"))


def test_a_downloaded_file_is_not_fetched_again(server, waits, tmp_path):
    first = android_disk._download(f"{server}/lib.deb", SHA256, tmp_path)

    assert android_disk._download(f"{server}/lib.deb", SHA256, tmp_path) == first
    assert _Scripted.served == ["file"]
