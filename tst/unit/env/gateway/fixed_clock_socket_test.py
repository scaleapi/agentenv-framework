"""Fixed mode (FD-7183) over real loopback sockets: an agent's MCP client that sends its AgentEnv-Role header over
streamable HTTP is the role its work window names, so its calls are charged, and another role's are not."""
from __future__ import annotations

import httpx
import pytest
from pytest_socket import enable_socket

from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.gateway import Gateway
from tst.unit.env.gateway.deferred_calls_socket_test import _client, _serve

T0 = "2026-11-08T17:00:00Z"


@pytest.fixture(autouse=True)
def _disable_network():
    """Override the suite-wide socket block (tst/unit/conftest.py) for this module: loopback is the point here."""
    enable_socket()
    yield


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_the_role_an_mcp_client_sends_is_the_one_charged(tmp_path, monkeypatch):
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gw = Gateway(host="127.0.0.1", port=0, server_name="t", internal_mcp_servers=[])

    def app_lookup() -> str:
        """Look something up."""
        return "found"
    gw._mcp.add_tool(app_lookup, name="app_lookup")
    server, url = await _serve(gw._asgi_app())
    try:
        async with httpx.AsyncClient(base_url=url) as http:
            r = await http.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 0})
            assert r.status_code == 200, r.text
            assert (await http.put("/clock/fixed", json={"on": True, "seconds_per_tool_call": 60})).status_code == 200
            r = await http.put("/clock/fixed/window", json={"window": "turn-1", "roles": ["solver"]})
            assert r.status_code == 200, r.text

            async with _client(url, "solver") as solver, _client(url, "verifier") as verifier:
                assert not (await solver.call_tool("app_lookup", {})).isError
                assert not (await verifier.call_tool("app_lookup", {})).isError
            state = (await http.get("/clock/state")).json()
            assert state["virtual_time"] == "2026-11-08T17:01:00Z"
            assert state["fixed"]["by_role"] == {"solver": {"calls": 1, "virtual_seconds": 60.0}}
    finally:
        await server.shutdown()
