from __future__ import annotations

import pytest

from agent_env.env import topology
from agent_env.env.topology import Nodes, OffDatabase, database_nodes, segments

NODES = Nodes(servers=("slack", "github", "shell"), sites=("shop",), browser="playwright-mcp")


def _segments(**named) -> dict:
    return {"segments": {name: list(entries) for name, entries in named.items()}}


@pytest.mark.parametrize("empty", [None, {}, {"segments": {}}])
def test_a_topology_that_names_no_segment_is_the_default(empty):
    assert topology.is_default(empty)
    assert topology.named_segments(empty) == frozenset()
    assert segments(empty, NODES) == segments(None, NODES)


def test_no_topology_is_the_built_in_segments():
    assert segments(None, NODES) == {
        "env": {"server:slack", "server:github", "server:shell", "site:shop", "db"},
        "sites": {"browser", "site:shop"},
    }
    assert list(segments(None, Nodes(servers=("slack",)))) == ["env"]


def test_a_named_segment_replaces_its_built_in_and_any_other_name_adds_one_after_them():
    members = segments(_segments(dev=["shell", "github"], env=["@servers", "-shell", "@db"]), NODES)
    assert list(members) == ["env", "sites", "dev"]
    assert members["env"] == {"server:slack", "server:github", "db"}
    assert members["dev"] == {"server:shell", "server:github"}
    assert members["sites"] == {"browser", "site:shop"}


def test_a_minus_leaves_a_node_out_wherever_it_stands():
    assert (segments(_segments(env=["-shell", "@servers"]), NODES)["env"]
            == segments(_segments(env=["@servers", "-shell"]), NODES)["env"]
            == {"server:slack", "server:github"})


def test_only_the_servers_and_sites_beside_the_state_store_get_the_database():
    members = segments(_segments(env=["@servers", "-shell", "@db"], dev=["shell", "@sites"]), NODES)
    assert database_nodes(members) == {"server:slack", "server:github"}


def test_a_topology_that_cant_name_the_nodes_is_refused_with_every_reason():
    with pytest.raises(ValueError, match="no server or site named 'gitlab'.*no server or site named 'jira'"):
        segments(_segments(dev=["gitlab"], ops=["jira"]), NODES)


@pytest.mark.parametrize("bad, problem", [
    ("segments", "topology is a table with a segments table"),
    ({"edges": []}, "topology takes segments only, not 'edges'"),
    ({"segments": []}, "topology.segments is a table of segment names, each a list of entries"),
    (_segments(Dev_2=["slack"]), "a segment's name is lowercase letters, digits and hyphens"),
    ({"segments": {"dev": "slack"}}, "topology.segments.dev is a list of names"),
    (_segments(dev=["slack", "gateway"]), "the gateway is in every segment, so leave it out"),
    (_segments(dev=["@everything"]), "there is no group @everything"),
    (_segments(dev=["@sidecars"]), "there is no group @sidecars"),
    (_segments(dev=["gitlab"]), "the env has no server or site named 'gitlab' (the website browser is @browser)"),
])
def test_a_topology_that_cant_place_the_env_says_why(bad, problem):
    found = topology.problems(bad, Nodes(servers=("slack",), sites=("shop",)))
    assert any(problem in line for line in found), found


def test_a_topology_names_the_browser_by_its_name_or_its_group():
    assert topology.problems(_segments(web=["playwright-mcp", "@sites"]),
                             Nodes(sites=("shop",), browser="playwright-mcp")) == []
    assert topology.problems(_segments(web=["@browser", "@sites"]), Nodes(sites=("shop",))) == []


def test_a_browser_on_a_sandbox_of_its_own_joins_no_segment():
    apart = Nodes(sites=("shop",), browser_apart=True)
    assert topology.problems(_segments(web=["@browser", "@sites"]), apart) == [
        "topology.segments.web: @browser names the website browser, which runs on a sandbox of its own and joins no "
        "segment"]
    assert topology.problems(_segments(web=["-@browser", "@sites"]), apart) != []
    assert topology.problems(_segments(web=["chromium"]), apart) == [
        "topology.segments.web: the env has no server or site named 'chromium' (the website browser runs on a sandbox "
        "of its own and joins no segment)"]
    assert "sites" not in segments(None, apart)


def test_segments_that_are_not_a_table_are_refused_rather_than_read_as_none():
    assert not topology.is_default({"segments": None}) and not topology.is_default({"segments": []})
    assert topology.shape_problems({"segments": None}) == ["topology.segments is a table of segment names, each a list of entries"]
    assert topology.is_default(None) and topology.is_default({}) and topology.is_default({"segments": {}})


def test_the_servers_and_sites_that_share_no_segment_with_the_state_store_are_off_the_database():
    split = {"segments": {"env": ["github", "@db"], "dev": ["shell", "github"], "web": ["@browser", "@sites"]}}
    nodes = Nodes(servers=("shell", "github"), sites=("shop",))
    assert topology.off_database(split, nodes) == OffDatabase(servers=frozenset({"shell"}), sites=frozenset({"shop"}))
    assert topology.off_database(split, nodes).names == {"shell", "shop"}
    assert topology.off_database(_segments(dev=["shell", "github"]), nodes) == OffDatabase()
    assert topology.off_database(None, nodes) == OffDatabase() and not OffDatabase().names
