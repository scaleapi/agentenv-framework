from __future__ import annotations

import pytest

from agent_env.env import topology
from agent_env.env.topology import Site, Stack, realize

SHOP = Site("shop", backend="shop-website-backend", frontend="shop-website-frontend")
DOCS = Site("docs", backend="docs-website-backend")
NEWS = Site("news", backend="news-website-backend", live=True)
STACK = Stack(servers=("slack", "github", "shell"), sites=(SHOP, DOCS, NEWS), browser="playwright-mcp",
              sidecars=("relay",))


def _segments(**segments) -> dict:
    return {"segments": {name: list(entries) for name, entries in segments.items()}}


def _members(placement) -> dict[str, tuple[str, ...]]:
    return {network.name: network.services for network in placement.networks}


def test_no_topology_places_a_stack_on_the_env_network_and_the_browsers():
    placement = realize(None, STACK)
    assert _members(placement) == {
        "env-network": ("slack", "github", "shell", "shop-website-frontend", "shop-website-backend",
                        "docs-website-backend", "news-website-backend", "relay"),
        "website-network": ("playwright-mcp", "shop-website-frontend", "docs-website-backend"),
    }
    assert placement.db_networks == ("env-network",)
    assert placement.of("shop-website-frontend") == ("env-network", "website-network")
    assert all(placement.server_gets_schema(name) for name in STACK.servers)
    assert all(placement.site_gets_schema(site.name) for site in STACK.sites)
    assert not placement.warnings


def test_a_stack_without_a_browser_has_no_browser_network():
    assert realize(None, Stack(servers=("slack",), sites=(SHOP,))).names == ("env-network",)


@pytest.mark.parametrize("empty", [None, {}, {"segments": {}}])
def test_a_topology_that_names_no_segment_is_the_default(empty):
    assert topology.is_default(empty)
    assert realize(empty, STACK) == realize(None, STACK)


def test_a_segment_isolates_a_server_with_the_one_it_names():
    placement = realize(_segments(env=["@servers", "-shell", "@sites", "@db", "@sidecars"], dev=["shell", "github"]), STACK)
    assert placement.of("shell") == ("dev-segment",)
    assert placement.of("github") == ("env-network", "dev-segment")
    assert placement.of("slack") == ("env-network",)
    assert not placement.server_gets_schema("shell") and placement.server_gets_schema("github")
    assert placement.names == ("env-network", "website-network", "dev-segment")


def test_a_minus_leaves_a_node_out_wherever_it_stands():
    first = realize(_segments(env=["-shell", "@servers", "@db"]), STACK)
    last = realize(_segments(env=["@servers", "@db", "-shell"]), STACK)
    assert first == last and "shell" not in _members(first)["env-network"]


def test_a_server_in_no_segment_reaches_the_gateway_alone():
    placement = realize(_segments(env=["@servers", "-shell", "@sites", "@db", "@sidecars"]), STACK)
    assert placement.of("shell") == ("shell-link",)
    assert _members(placement)["shell-link"] == ("shell",)
    assert "shell is in no segment, so it reaches the gateway alone" in placement.warnings


def test_a_site_puts_its_front_door_in_a_segment_and_its_backend_only_beside_the_database():
    placement = realize(_segments(web=["shell", "@sites"]), STACK)
    assert _members(placement)["web-segment"] == ("shell", "shop-website-frontend", "docs-website-backend")


def test_a_site_off_the_databases_segment_keeps_its_frontend_reaching_its_backend_and_gets_no_database():
    placement = realize(_segments(env=["@servers", "@db"]), Stack(servers=("slack",), sites=(SHOP,)))
    assert _members(placement) == {"env-network": ("slack",),
                                   "shop-site": ("shop-website-frontend", "shop-website-backend")}
    assert not placement.site_gets_schema("shop")
    assert "site shop shares no segment with @db, so its backend gets no database" in placement.warnings


def test_a_database_in_no_segment_keeps_a_network_with_the_gateway():
    placement = realize(_segments(env=["@servers"]), Stack(servers=("slack",)))
    assert placement.db_networks == ("servicedb-link",) and not placement.server_gets_schema("slack")
    assert realize(_segments(env=["@servers"]), Stack(servers=("slack",), store_in_stack=False)).db_networks == ()


def test_an_external_store_still_serves_only_the_nodes_that_share_a_segment_with_it():
    placement = realize(_segments(env=["@servers", "-shell", "@db"]), Stack(servers=("slack", "shell"), store_in_stack=False))
    assert placement.server_gets_schema("slack") and not placement.server_gets_schema("shell")


def test_a_browser_that_shares_no_segment_with_a_site_is_warned_of():
    placement = realize(_segments(sites=["@browser"]), STACK)
    assert "the browser shares no segment with any site, so it can open none of them" in placement.warnings


def test_a_name_both_a_server_and_a_site_have_needs_its_kind():
    stack = Stack(servers=("shop",), sites=(SHOP,))
    with pytest.raises(ValueError, match="write server:shop or site:shop"):
        realize(_segments(dev=["shop"]), stack)
    assert _members(realize(_segments(dev=["server:shop"]), stack))["dev-segment"] == ("shop",)


@pytest.mark.parametrize("bad, problem", [
    ("segments", "topology is a table with a segments table"),
    ({"edges": []}, "topology takes segments only, not 'edges'"),
    ({"segments": []}, "topology.segments is a table of segment names, each a list of entries"),
    (_segments(Dev_2=["slack"]), "a segment's name is lowercase letters, digits and hyphens"),
    ({"segments": {"dev": "slack"}}, "topology.segments.dev is a list of names"),
    (_segments(dev=["slack", "gateway"]), "the gateway is in every segment, so leave it out"),
    (_segments(dev=["@everything"]), "there is no group @everything"),
    (_segments(dev=["gitlab"]), "the env has no server or site named 'gitlab'"),
])
def test_a_topology_that_cant_place_the_env_says_why(bad, problem):
    found = topology.problems(bad, servers=["slack"], sites=["shop"])
    assert any(problem in line for line in found), found


def test_a_topology_names_the_browser_by_its_name_or_its_group():
    assert topology.problems(_segments(web=["playwright-mcp", "@sites"]), servers=[], sites=["shop"],
                             browser="playwright-mcp") == []
    assert topology.problems(_segments(web=["@browser", "@sites"]), servers=[], sites=["shop"]) == []


def test_the_gateway_keeps_a_network_when_the_stack_runs_nothing_beside_it():
    assert realize(None, Stack(store_in_stack=False)).names == ("env-network",)
    assert realize({"segments": {"env": []}}, Stack(store_in_stack=False)).names == ("env-network",)


def test_a_live_sites_frontend_stays_where_the_site_is_placed():
    stack = Stack(sites=(Site("shop", backend="shop-backend", frontend="shop-frontend", live=True),), browser="playwright-mcp")
    placement = realize(None, stack)
    assert placement.of("shop-frontend") == ("env-network", "website-network")
    assert placement.of("shop-backend") == ("env-network",)


def test_segments_that_are_not_a_table_are_refused_rather_than_read_as_none():
    assert not topology.is_default({"segments": None}) and not topology.is_default({"segments": []})
    assert topology.shape_problems({"segments": None}) == ["topology.segments is a table of segment names, each a list of entries"]
    assert topology.is_default(None) and topology.is_default({}) and topology.is_default({"segments": {}})


def test_the_servers_and_sites_that_share_no_segment_with_the_state_store_are_off_the_database():
    split = {"segments": {"env": ["github", "@db"], "dev": ["shell", "github"], "web": ["@browser", "@sites"]}}
    assert topology.off_database(split, servers=["shell", "github"], sites=["shop"]) == ({"shell"}, {"shop"})
    assert topology.off_database(_segments(dev=["shell", "github"]), servers=["shell", "github"], sites=["shop"]) == (set(), set())
    assert topology.off_database(None, servers=["shell"], sites=["shop"]) == (set(), set())
