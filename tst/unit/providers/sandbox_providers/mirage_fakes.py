"""An in-memory Mirage daemon behind an ``httpx.MockTransport``, for the offline provider and sandbox tests."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import httpx

from agent_env.providers.sandbox_providers.mirage.sandbox import FILE_PIECE_BYTES

URL = "http://127.0.0.1:8765"
TOKEN = "mirage-test-token"

ShellAnswer = httpx.Response | Exception | dict[str, Any]


def error(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": code}})


class FakeMirage:
    """Workspaces, their files and their lines on a daemon at ``URL``. A create keeps the workspace's config. Each line
    answers with the next of ``shell_answers`` (a result dict, a response, or an exception to raise), then with
    ``shell_result``. A create answers ``create_answer`` when it is set: a response refuses it, an exception is raised
    after the workspace is made. ``token``, when set, is required on every call; else none may carry one."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.workspaces: dict[str, dict[str, Any]] = {}
        self.files: dict[tuple[str, str], bytes] = {}
        self.file_calls: list[tuple[str, str, int]] = []
        self.lines: list[tuple[str, str, str]] = []
        self.deleted: list[str] = []
        self.requests: list[httpx.Request] = []
        self.shell_answers: list[ShellAnswer] = []
        self.shell_result: Callable[[str], ShellAnswer] = lambda line: {}
        self.create_answer: httpx.Response | Exception | None = None

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert f"{request.url.scheme}://{request.url.netloc.decode()}" == URL
        expected = f"Bearer {self.token}" if self.token else None
        assert request.headers.get("Authorization") == expected
        parts = request.url.path.strip("/").split("/")
        if parts == ["v1", "health"]:
            return httpx.Response(200, json={"status": "ok", "workspaces": len(self.workspaces)})
        if parts == ["v1", "workspaces"] and request.method == "POST":
            return self._create(json.loads(request.content))
        workspace_id = parts[2]
        if workspace_id not in self.workspaces:
            return error(404, "not_found")
        route = parts[3:]
        if not route and request.method == "DELETE":
            del self.workspaces[workspace_id]
            self.deleted.append(workspace_id)
            return httpx.Response(204)
        if not route:
            return httpx.Response(200, json={"id": workspace_id, "status": "running"})
        if route == ["shell"]:
            return self._shell(workspace_id, json.loads(request.content))
        if route in (["vfs", "write"], ["vfs", "append"]):
            return self._write(workspace_id, route[1], json.loads(request.content))
        return error(404, "not_found")

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        if isinstance(self.create_answer, httpx.Response):
            return self.create_answer
        if body["id"] in self.workspaces:
            return error(409, "conflict")
        self.workspaces[body["id"]] = body["config"]
        if self.create_answer is not None:
            raise self.create_answer
        return httpx.Response(201, json={"id": body["id"], "status": "running"})

    def _shell(self, workspace_id: str, body: dict[str, Any]) -> httpx.Response:
        self.lines.append((workspace_id, body["command"], body["cwd"]))
        answer = self.shell_answers.pop(0) if self.shell_answers else self.shell_result(body["command"])
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json={"exit_code": answer.get("exit_code", 0), "stdout": answer.get("stdout", ""),
                                         "stderr": answer.get("stderr", ""), "decision": None, "line_id": "l1"})

    def _write(self, workspace_id: str, call: str, body: dict[str, Any]) -> httpx.Response:
        data = base64.b64decode(body["data"])
        assert len(data) <= FILE_PIECE_BYTES
        self.file_calls.append((call, body["path"], len(data)))
        key = (workspace_id, body["path"])
        self.files[key] = (self.files.get(key, b"") if call == "append" else b"") + data
        return httpx.Response(200, json={})
