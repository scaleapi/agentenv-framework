"""Which installed distribution supplies a class, which agent-env plugins are installed and how a distribution was
installed, read from metadata alone and never naming a path."""

import json
from importlib.metadata import EntryPoint

import pytest

from agent_env.plugins import _provenance, distribution_of, distribution_version, install_origin
from agent_env.plugins._requirements import installed
from agent_env.task_step.task_steps.deploy_env import DeployEnvTaskStep


class _Unpackaged:
    pass


class _Dist:
    def __init__(self, direct_url):
        self._text = None if direct_url is None else json.dumps(direct_url)

    def read_text(self, name):
        return self._text if name == "direct_url.json" else None


def test_agent_envs_own_classes_are_its_own():
    assert distribution_of(DeployEnvTaskStep) == "agentenv-framework"
    assert distribution_version(DeployEnvTaskStep) == installed("agentenv-framework")
    assert distribution_of("agentenv_protocol.client:Client") == "agentenv-framework-protocol"


def test_a_class_an_entry_point_names_is_its_distributions_without_importing_it(monkeypatch):
    monkeypatch.setattr(_provenance, "_entry_point_classes", lambda: {"acme_steps.grade:Grade": "acme-steps"})

    assert distribution_of("acme_steps.grade:Grade") == "acme-steps"
    assert distribution_of(_Unpackaged) is None  # a module on the path, as a test's


@pytest.mark.parametrize("direct_url, origin", [
    (None, "index"),
    ({"url": "https://github.com/acme/steps", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}, "vcs@abc123"),
    ({"url": "file:///home/someone/steps", "dir_info": {"editable": True}}, "editable"),
    ({"url": "file:///home/someone/steps.whl", "archive_info": {}}, "local"),
])
def test_an_install_is_named_by_its_kind_never_its_path(monkeypatch, direct_url, origin):
    monkeypatch.setattr(_provenance, "distribution", lambda name: _Dist(direct_url))

    assert install_origin("acme-steps") == origin
    assert "/home/someone" not in origin


def test_a_distribution_that_isnt_installed_has_no_origin():
    assert install_origin("no-such-distribution-anywhere") is None


class _Metadata(dict):
    def __getitem__(self, key):
        return self.get(key)


class _Installed:
    def __init__(self, name, version, points):
        self.metadata, self.version = _Metadata(Name=name), version
        self.entry_points = [EntryPoint(name=n, value=v, group=g) for g, n, v in points]


def test_plugins_and_their_classes_are_read_through_each_distribution_on_every_python(monkeypatch):
    found = [_Installed("Acme_Steps", "1.2.0", [("agent_env.task_steps", "grade", "acme_steps.grade:Grade")]),
             _Installed("agentenv-framework", "9.9", [("agent_env.bundles", "hello", "agent_env.examples")]),
             _Installed("unrelated", "1.0", [("console_scripts", "x", "x:main")]),
             _Installed(None, "0", [("agent_env.envs", "nameless", "nameless:Env")])]
    monkeypatch.setattr(_provenance, "distributions", lambda: found)
    _provenance.installed_plugins.cache_clear()
    _provenance._entry_point_classes.cache_clear()
    try:
        assert _provenance.installed_plugins() == {"acme-steps": "1.2.0"}
        assert distribution_of("acme_steps.grade:Grade") == "acme-steps"
    finally:
        _provenance.installed_plugins.cache_clear()
        _provenance._entry_point_classes.cache_clear()
