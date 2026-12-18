"""Hermes holds no credential in its environment, so neither does any command it runs: every way Hermes starts one
copies its own environment, minus the names its scrubs list, and none lists LITELLM_API_KEY. The endpoint's key and
headers reach Hermes in the profile's config instead, a file only its owner reads."""

from __future__ import annotations

import json
import re
import stat

import pytest

from tst.unit.agents.hermes.agent import AGENT_DIR, agent_egress, hermes_bridge

# What agent-env gives the agent's sandbox: the model endpoint and its credentials, the control token, the object
# store's shared credentials, and a task's own token; then what isn't a credential.
CREDENTIALS = {"LITELLM_API_KEY": "sk-model", "LITELLM_EXTRA_HEADERS": '{"Authorization": "Bearer h"}',
               "AGENTENV_CONTROL_TOKEN": "ctl", "AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "aws-secret",
               "AWS_SESSION_TOKEN": "aws-session", "GITHUB_TOKEN": "gh", "my_api_key": "lower"}
OTHERS = {"LITELLM_BASE_URL": "https://litellm.example.com", "PATH": "/usr/bin", "TZ": "America/Chicago",
          "SSL_CERT_FILE": "/etc/agentenv/ca-bundle.pem", "A2A_PORT": "8000", "HOME": "/data"}


@pytest.mark.parametrize("armed", [False, True])
def test_the_turns_process_gets_none_of_the_servers_credentials_and_all_else(armed):
    environ = {**CREDENTIALS, **OTHERS, agent_egress.EGRESS_PROXY_ENV: "http://127.0.0.1:3128"}

    env = hermes_bridge.cli_env(environ, hermes_bridge.profile_dir("ctx-0"), armed=armed)

    assert not set(CREDENTIALS) & set(env)
    assert {name: env[name] for name in OTHERS} == OTHERS


@pytest.mark.asyncio
@pytest.mark.parametrize("armed", [False, True])
async def test_the_endpoints_key_reaches_hermes_in_its_profiles_config_which_only_its_owner_reads(
        monkeypatch, fake_hermes, folders, armed):
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(hermes_bridge, "clock_armed", lambda: armed)

    result = await hermes_bridge.run_hermes(prompt="go", context_id="ctx-k", workspace=str(folders), web_tools=True)

    ran = json.loads(fake_hermes.read_text())
    assert result.error is None
    assert not set(CREDENTIALS) & set(ran["names"])
    config_file = hermes_bridge.profile_dir("ctx-k") / "config.yaml"
    provider = json.loads(config_file.read_text())["providers"]["litellm"]
    assert provider["api_key"] == "sk-model" and "key_env" not in provider
    assert provider["extra_headers"] == {"authorization": "Bearer h"}
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o600


def test_a_config_written_before_keeps_to_its_owner_too(tmp_path, monkeypatch):
    monkeypatch.setattr(hermes_bridge, "HERMES_ROOT", tmp_path)
    home = hermes_bridge.profile_dir("ctx-old")
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}")
    (home / "config.yaml").chmod(0o644)

    hermes_bridge.prepare_profile("ctx-old", {"model": {}}, None)

    assert stat.S_IMODE((home / "config.yaml").stat().st_mode) == 0o600


def test_with_no_key_the_profile_names_none(tmp_path):
    config = hermes_bridge.build_config("m", None, {}, None, tmp_path, {"LITELLM_BASE_URL": "https://x.example"},
                                        web_tools=True)

    assert config["providers"]["litellm"] == {"api": "https://x.example/v1", "transport": "chat_completions"}


def test_the_config_key_was_checked_against_the_hermes_the_image_installs():
    pinned = re.search(r"^ARG HERMES_COMMIT=(\w+)$", (AGENT_DIR / "Dockerfile").read_text(), re.MULTILINE).group(1)

    assert hermes_bridge.API_KEY_CONFIG_COMMIT == pinned, (
        "Hermes moved: check that a providers entry still takes its key as api_key, then move API_KEY_CONFIG_COMMIT")
