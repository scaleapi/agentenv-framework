"""Each turn's settings, environment and relay rewrite (muse_bridge): the CLI runs a model by its bare Meta id, so it
keeps the prompts, reminders and effort defaults Meta keyed on it, and the relay hands the endpoint its own name for
it; header values reach the CLI as environment, never the file; the CLI's tools are selected by its own names."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web

from tst.unit.agents.muse_code.agent import muse_bridge

RELAY = "http://127.0.0.1:4000/token"


@pytest.mark.parametrize("model, bare", [("meta_ai/muse-spark-1.3", "muse-spark-1.3"), ("muse-spark-1.3", "muse-spark-1.3"),
                                         ("litellm/meta_ai/muse-spark-1.2", "muse-spark-1.2")])
def test_the_cli_runs_a_model_by_its_bare_id(model, bare):
    assert muse_bridge.cli_model(model) == bare


@pytest.mark.parametrize("requested, configured, named", [
    ("muse-spark-1.3", "meta_ai/muse-spark-1.3", "meta_ai/muse-spark-1.3"),
    ("muse-spark-1.2", "meta_ai/muse-spark-1.3", "meta_ai/muse-spark-1.2"),
    ("muse-spark-1.3", "muse-spark-1.3", "muse-spark-1.3"),
    ("meta_ai/muse-spark-1.3", "meta_ai/muse-spark-1.3", "meta_ai/muse-spark-1.3"),
])
def test_the_endpoint_gets_its_own_name_for_the_model_the_cli_asked_for(requested, configured, named):
    assert muse_bridge.endpoint_model(requested, configured) == named


def test_the_relay_renames_the_model_and_leaves_the_rest_of_the_call(monkeypatch):
    monkeypatch.setattr(muse_bridge, "env_date_rewrite", _unchanged)
    rewrite = muse_bridge.relay_rewrite("meta_ai/muse-spark-1.3")
    call = {"model": "muse-spark-1.3", "stream": True, "reasoning": {"effort": "max"}, "input": []}

    sent = json.loads(asyncio.run(rewrite(json.dumps(call).encode())))

    assert sent == {**call, "model": "meta_ai/muse-spark-1.3"}
    catalog = b"not a call"
    assert asyncio.run(rewrite(catalog)) == catalog


async def _unchanged(body: bytes) -> bytes:
    return body


def test_header_values_reach_the_cli_as_environment_the_settings_name_never_as_text_in_them(tmp_path):
    servers = {"mail": {"url": "http://gw/mcp/mail", "headers": {"X-Token": "gw-secret", "AgentEnv-Role": "old"}}}
    settings, secrets = muse_bridge.build_settings(
        RELAY, servers, {"x-litellm-tags": "taskId:t", "x-gateway-key": "model-secret"}, "buyer",
        system_prompt="Be terse.", tools=["read_file", "mcp__mail__*"])
    muse_bridge.write_settings(tmp_path, settings)
    written = (tmp_path / "muse" / "settings.json").read_text()

    assert "gw-secret" not in written and "model-secret" not in written
    stored = json.loads(written)
    assert stored["schema_version"] == 1 and stored["telemetry"] == {"enabled": False}
    assert stored["contributor_mode_enabled"] is False
    transport = stored["endpoint_transport"]
    assert transport["base_url"] == f"{RELAY}/v1" and transport["auth"] == "bearer"
    assert {name: secrets[variable] for name, variable in transport["env_http_headers"].items()} == {
        "x-litellm-tags": "taskId:t", "x-gateway-key": "model-secret"}
    server = stored["mcp_servers"]["mail"]
    assert server["transport"] == "streamable_http" and server["url"] == "http://gw/mcp/mail"
    resolved = {name: secrets[value.removeprefix("${").removesuffix("}")] for name, value in server["headers"].items()}
    assert resolved == {"X-Token": "gw-secret", "AgentEnv-Role": "buyer"}
    assert stored["run"] == {"system_prompt_append": "Be terse.", "toolset": ["read_file", "mcp__mail__*"]}
    assert (tmp_path / "muse" / "settings.json").stat().st_mode & 0o777 == 0o600


def test_settings_without_servers_prompt_or_selection_say_nothing_of_them():
    settings, secrets = muse_bridge.build_settings(RELAY, None, {}, None)

    assert set(settings) == {"schema_version", "endpoint_transport", "telemetry", "contributor_mode_enabled"}
    assert "env_http_headers" not in settings["endpoint_transport"] and secrets == {}


@pytest.mark.parametrize("selection, web_tools, servers, expected", [
    (None, True, ["mail"], None),
    (None, False, [], None),
    ({"only": ["read_file", "bash", "web_search"]}, True, ["mail", "peer-agents"],
     ["read_file", "bash", "web_search", "mcp__mail__*", "mcp__peer_agents__*"]),
    ({"only": ["read_file", "web_search"]}, False, [], ["read_file"]),
    ({"only": ["web_search"]}, False, ["mail"], []),
    ({"disable": "*"}, True, ["mail"], []),
    ({"disable": "*"}, True, [], []),
])
def test_tools_are_selected_by_the_clis_own_names(selection, web_tools, servers, expected):
    tools = muse_bridge.MuseTools.model_validate(selection) if selection is not None else None

    assert muse_bridge.toolset(tools, web_tools=web_tools, servers=servers) == expected


@pytest.mark.parametrize("server, selector", [("mail", "mcp__mail__*"), ("peer-agents", "mcp__peer_agents__*"),
                                              ("a.b c", "mcp__a_b_c__*")])
def test_an_mcp_servers_tools_are_selected_by_the_name_the_cli_gives_them(server, selector):
    assert muse_bridge.mcp_selector(server) == selector


def test_a_denylist_keeps_every_other_tool_of_the_pinned_cli():
    tools = muse_bridge.MuseTools.model_validate({"disable": ["bash", "subagent_spawn"]})

    kept = muse_bridge.toolset(tools, web_tools=False)

    assert "bash" not in kept and "subagent_spawn" not in kept and "web_fetch" not in kept
    assert "read_file" in kept and len(kept) == len(muse_bridge.MUSE_TOOLS) - 4


def test_the_cli_env_holds_the_contexts_homes_the_key_and_no_rival_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path))
    environ = {"LITELLM_API_KEY": "the-key", "MUSE_MODEL": "other", "PATH": "/bin", "NO_PROXY": "gw.internal"}

    env = muse_bridge.cli_env("ctx", environ, secrets={"AGENTENV_MODEL_HEADER_0": "v"})

    config, data = muse_bridge.context_homes("ctx")
    assert env["XDG_CONFIG_HOME"] == str(config) and env["XDG_DATA_HOME"] == str(data)
    assert env["META_API_KEY"] == "the-key" and env["AGENTENV_MODEL_HEADER_0"] == "v"
    assert "MUSE_MODEL" not in env and env["PATH"] == "/bin"
    assert env["TBH_DISABLE_TELEMETRY"] == "1" and env["MUSE_NO_AUTO_UPDATE"] == "1"
    assert env["TBH_CREDENTIAL_BACKEND"] == "file" and env["MUSE_CONTRIBUTOR_MODE"] == "0"
    assert env["NO_PROXY"].split(",")[:3] == ["127.0.0.1", "localhost", "gw.internal"] == env["no_proxy"].split(",")[:3]


def test_each_context_has_homes_of_its_own(monkeypatch, tmp_path):
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path))

    assert muse_bridge.context_homes("a") != muse_bridge.context_homes("b")
    assert muse_bridge.context_homes("a/../b")[0].parent.parent == tmp_path


def test_a_session_log_is_found_under_the_day_it_began(monkeypatch, tmp_path):
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path))
    assert muse_bridge.session_log("ctx", "s-1") is None
    log = muse_bridge.context_homes("ctx")[1] / "muse" / "sessions" / "2026" / "11" / "29" / "s-1" / "session.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("")

    assert muse_bridge.session_log("ctx", "s-1") == log and muse_bridge.session_log("ctx", "s-2") is None


def test_a_calls_headers_say_which_session_and_role_it_came_from():
    described = muse_bridge.describe_call({"X-Tbh-Session-Id": "child", "x-tbh-root-session-id": "root",
                                           "x-tbh-parent-thread-id": "root", "x-tbh-agent-role": "reminder:goal"},
                                          json.dumps({"model": "m", "reasoning": {"effort": "max"}}).encode())

    assert described == {"muse": {"session": "child", "root_session": "root", "parent": "root",
                                  "role": "reminder:goal", "effort": "max"}}
    assert muse_bridge.describe_call({}, b"not json") == {
        "muse": dict.fromkeys(("session", "root_session", "parent", "role", "effort"))}


@pytest.mark.parametrize("effort, asked", [(None, None), ("none", "minimal"), ("low", "low"), ("max", "max")])
def test_effort_is_the_runs_but_none_asks_for_minimal(effort, asked):
    assert muse_bridge.effort_for(effort) == asked


def test_the_runs_tags_join_the_configured_ones_and_authorization_stays_the_clis(monkeypatch):
    environ = {muse_bridge.MODEL_HEADERS_ENV: json.dumps({"X-LiteLLM-Tags": "team:x,taskId:old",
                                                          "Authorization": "Bearer nope", "x-extra": "1"})}
    attribution = {"x-litellm-customer-id": "proj", "x-litellm-tags": "projectId:proj,taskId:new"}

    headers = muse_bridge.provider_headers(environ, attribution)

    assert headers == {"x-litellm-tags": "team:x,taskId:old,projectId:proj", "x-extra": "1",
                       "x-litellm-customer-id": "proj"}


def test_images_go_with_image_and_other_files_by_their_paths():
    prompt, images = muse_bridge.split_attachments("go", ["/in/shot.PNG", "/in/notes.csv", "/in/pic.webp"])

    assert images == ["/in/shot.PNG", "/in/pic.webp"]
    assert prompt == "go\n\nAttached files:\n- /in/notes.csv"


SPARK = {"id": "muse-spark-1.3", "object": "model", "metadata": {"muse-code": {
    "name": "muse-spark-1.3", "limit": {"context": 1007997, "output": 128000},
    "cost": {"currency": "USD", "input": "1.25", "output": "4.25", "cached": "0.15"}}}}


def test_a_turn_is_priced_at_the_catalogs_list_prices_by_model():
    usage = muse_bridge.Usage(tool_call_count=1, input_tokens=3_000_000, output_tokens=200_000,
                              cache_read_tokens=1_000_000, input_includes_cache=True, models=[
                                  {"model": "meta_ai/muse-spark-1.3", "calls": 2, "input_tokens": 3_000_000,
                                   "output_tokens": 200_000, "cache_read_tokens": 1_000_000,
                                   "input_includes_cache": True}])
    prices = {"muse-spark-1.3": {"input": 1.25, "output": 4.25, "cached": 0.15}}

    priced = muse_bridge.priced(usage, prices)

    assert priced.models[0].cost_usd == pytest.approx(2 * 1.25 + 0.15 + 0.2 * 4.25)
    assert priced.cost_usd == pytest.approx(priced.models[0].cost_usd)
    assert priced.models[0].model == "meta_ai/muse-spark-1.3" and priced.input_tokens == 3_000_000


def test_a_model_the_catalog_doesnt_price_or_a_call_without_usage_leaves_the_turn_unpriced():
    row = {"model": "meta_ai/muse-spark-1.3", "input_tokens": 10, "output_tokens": 1}
    other = {"model": "meta_ai/muse-image-1.0", "input_tokens": 10, "output_tokens": 1}
    prices = {"muse-spark-1.3": {"input": 1.0, "output": 1.0, "cached": 0.1}}

    mixed = muse_bridge.priced(muse_bridge.Usage(models=[row, other]), prices)
    unreported = muse_bridge.priced(
        muse_bridge.Usage(models=[row], provider_details={"unreported_calls": 1}), prices)

    assert mixed.models[0].cost_usd is not None and mixed.models[1].cost_usd is None and mixed.cost_usd is None
    assert unreported.models[0].cost_usd is not None and unreported.cost_usd is None


@pytest.mark.usefixtures("socket_enabled")
def test_the_catalog_is_read_from_the_endpoints_root_once_with_the_key_and_prices_its_models(monkeypatch):
    seen: list[dict] = []

    async def models(request):
        seen.append({"path": request.path, "auth": request.headers.get("Authorization")})
        return web.json_response({"object": "list", "data": [SPARK, {"id": "free", "metadata": {}}]})

    async def scenario():
        app = web.Application()
        app.router.add_get("/muse-code/models", models)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        environ = {"LITELLM_BASE_URL": f"http://127.0.0.1:{port}/v1", "LITELLM_API_KEY": "the-key"}
        try:
            return await muse_bridge.read_catalog(environ), await muse_bridge.read_catalog(environ)
        finally:
            await runner.cleanup()

    monkeypatch.setattr(muse_bridge, "_catalog", None)
    first, second = asyncio.run(scenario())

    assert first == second and json.loads(first)["data"][0] == SPARK
    assert seen == [{"path": "/muse-code/models", "auth": "Bearer the-key"}]
    assert muse_bridge.catalog_prices(first) == {"muse-spark-1.3": {"input": 1.25, "output": 4.25, "cached": 0.15}}


@pytest.mark.usefixtures("socket_enabled")
def test_a_catalog_that_cant_be_read_is_none_and_is_tried_again_by_the_next_turn(monkeypatch):
    monkeypatch.setattr(muse_bridge, "_catalog", None)
    monkeypatch.setattr(muse_bridge, "_CATALOG_RETRY_S", 0)
    environ = {"LITELLM_BASE_URL": "http://127.0.0.1:9/v1", "LITELLM_API_KEY": "k"}

    assert asyncio.run(muse_bridge.read_catalog(environ)) is None
    assert muse_bridge._catalog is None


@pytest.mark.parametrize("catalog", [None, b"not json", b"[]", b'{"data": [{"id": "x", "metadata": {"muse-code": {"cost": '
                                                                    b'{"currency": "EUR", "input": "1", "output": "1", '
                                                                    b'"cached": "1"}}}}]}'])
def test_a_catalog_with_no_usd_prices_prices_nothing(catalog):
    assert muse_bridge.catalog_prices(catalog) == {}


def test_the_tool_names_and_date_pattern_are_checked_against_the_cli_the_image_pins():
    dockerfile = (muse_bridge.Path(muse_bridge.__file__).parent / "Dockerfile").read_text()
    pin = next(line.split("=", 1)[1] for line in dockerfile.splitlines() if line.startswith("ARG MUSE_VERSION="))

    assert muse_bridge.TOOLS_CLI_VERSION == pin.split("-", 1)[0]


def test_each_answered_call_the_relay_hands_the_atif_copy_carries_its_list_cost():
    fed: list[tuple[str, dict]] = []
    sink = muse_bridge.priced_calls(lambda name, record: fed.append((name, record)),
                                    {"muse-spark-1.3": {"input": 1.25, "output": 4.25, "cached": 0.15}})
    answered = {"type": "agentenv.model_call", "model": "meta_ai/muse-spark-1.3", "outcome": "answered",
                "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_tokens": 500_000,
                          "input_includes_cache": True}}
    refused = {"type": "agentenv.model_call", "model": "meta_ai/muse-spark-1.3", "outcome": "refused", "status": 502}
    other = {**answered, "model": "meta_ai/muse-image-1.0"}

    for record in (answered, refused, other):
        sink(record)

    assert [name for name, _ in fed] == ["calls"] * 3
    assert fed[0][1]["cost_usd"] == pytest.approx(0.5 * 1.25 + 0.5 * 0.15 + 0.1 * 4.25)
    assert fed[1][1] == refused and fed[2][1] == other
