"""A Config says how the file it reads was found, never where: from AGENT_ENV_CONFIG, by walking up, or none."""

from agent_env.config.runtime import Config


def test_agent_env_config_is_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("")
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(path))

    assert Config().config_found_by() == "environment"


def test_a_file_found_walking_up_is_discovered(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    (tmp_path / ".agentenv").mkdir()
    (tmp_path / ".agentenv" / "config.toml").write_text("")
    (tmp_path / "deeper").mkdir()
    monkeypatch.chdir(tmp_path / "deeper")

    assert Config().config_found_by() == "discovered"


def test_no_file_is_none(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)

    assert Config().config_found_by() == "none"
