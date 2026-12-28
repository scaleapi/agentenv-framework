"""A slot's compose file fits its walls, and the default stack's is the file it has always been."""

from __future__ import annotations

import copy
import re
from ipaddress import ip_address
from pathlib import Path

import pytest
import yaml

from agent_env.env.gateway.constants import DOOR_ROUTES_ENV, DOOR_TOKEN_ENV
from agent_env.providers.env_providers.env_gateway_provider import MCPServerConfig, SidecarConfig
from agent_env.providers.env_providers.slot_compose import (
    DOOR_COMMAND,
    DOOR_SERVICE_NAME,
    slot_compose,
    slot_compose_problems,
    slot_resolv_conf,
)
from agent_env.providers.env_providers.stack_layout import DEFAULT_STACK_LAYOUT, StackLayout
from agent_env.providers.sandbox_providers.shared_box_walls import slot_bridges, slot_networks
from tst.unit.providers.env_providers.compose_fixture import _Image, render

GOLDEN = Path(__file__).parent / "golden" / "default_stack_compose.yml"
SLOT = StackLayout.for_slot(3)
# How far the fixture's default stack shifts each published port (compose_fixture's ``host_port``).
DEFAULT_SHIFT = 1000
TOKEN = "door-token-value"
# A URL's host, as a service's settings name the service they reach: http://gateway:18765, postgres://u:p@servicedb:5432.
_URL_HOST = re.compile(r"[a-z]+://(?:[^@/\s,]*@)?([A-Za-z0-9.-]+):\d+")


def test_the_default_stack_renders_byte_for_byte_as_before():
    assert render() == GOLDEN.read_text()
    assert render(stack_layout=DEFAULT_STACK_LAYOUT, door_token=None) == GOLDEN.read_text()


@pytest.fixture(scope="module")
def slot() -> dict:
    return yaml.safe_load(render(stack_layout=SLOT, door_token=TOKEN, host_port=SLOT.host_port))


def _networks(service: dict) -> dict[str, str]:
    return {network: config["ipv4_address"] for network, config in service["networks"].items()}


def _extra_hosts(service: dict) -> dict[str, str]:
    return dict(entry.split(":", 1) for entry in service.get("extra_hosts") or [])


def _names_used(name: str, service: dict) -> set[str]:
    """The hosts a service's settings reach other services by: URL hosts, the gateway's bare internal server names,
    the door's upstreams."""
    env = dict(entry.split("=", 1) for entry in service.get("environment") or [])
    used = {host for value in env.values() for host in _URL_HOST.findall(value)}
    used |= {entry for entry in env.get("INTERNAL_MCP_SERVERS", "").split(",") if entry and "=" not in entry}
    used |= {route.split("=", 1)[1].rsplit(":", 1)[0] for route in env.get(DOOR_ROUTES_ENV, "").split(",") if route}
    return {host for host in used if "." not in host and host != name}


def test_every_service_runs_under_gvisor_with_the_slots_resolvers(slot):
    for service in slot["services"].values():
        assert service["runtime"] == "runsc"
        assert f"{SLOT.app_dir}/resolv.conf:/etc/resolv.conf:ro" in service["volumes"]


def test_every_service_runs_in_the_slots_capped_cgroup(slot):
    assert {service["cgroup_parent"] for service in slot["services"].values()} == {"/agentenv-slots/s3"}


def test_the_slots_networks_have_its_subnets_and_bridges_and_no_ipv6(slot):
    subnets, bridges = slot_networks(3), slot_bridges(3)
    assert slot["networks"] == {
        "env-network": {"driver": "bridge", "enable_ipv6": False,
                        "driver_opts": {"com.docker.network.bridge.name": bridges.env},
                        "ipam": {"config": [{"subnet": str(subnets.env)}]}},
        "website-network": {"driver": "bridge", "enable_ipv6": False,
                            "driver_opts": {"com.docker.network.bridge.name": bridges.website},
                            "ipam": {"config": [{"subnet": str(subnets.website)}]}},
    }


def test_every_service_has_its_own_fixed_address_in_the_slots_subnets(slot):
    subnet = {"env-network": slot_networks(3).env, "website-network": slot_networks(3).website}
    seen = [address for service in slot["services"].values() for address in _networks(service).values()]
    assert len(seen) == len(set(seen))
    for service in slot["services"].values():
        for network, address in _networks(service).items():
            assert ip_address(address) in subnet[network] and ip_address(address) != subnet[network][1]


def test_extra_hosts_name_every_service_a_service_reaches_and_only_on_a_network_they_share(slot):
    services = slot["services"]
    for name, service in services.items():
        hosts = _extra_hosts(service)
        missing = _names_used(name, service) - set(hosts)
        assert not missing, f"{name} can't resolve {missing}"
        for peer, address in hosts.items():
            if peer == "host.docker.internal":
                continue
            shared = set(_networks(service)) & set(_networks(services[peer]))
            assert address in {_networks(services[peer])[network] for network in shared}, (name, peer)
    assert set(_extra_hosts(services["browser"])) == {"gateway", "shop-website-frontend", "blog-website-backend"}
    assert "servicedb" not in _extra_hosts(services["browser"])


def test_only_the_door_publishes_and_it_takes_every_port_the_default_stack_published(slot):
    default = yaml.safe_load(GOLDEN.read_text())["services"]
    published = {name: service["ports"] for name, service in default.items() if "ports" in service}
    assert [name for name, service in slot["services"].items() if "ports" in service] == [DOOR_SERVICE_NAME]
    door = slot["services"][DOOR_SERVICE_NAME]
    expected_ports, expected_routes = [], []
    for name, specs in published.items():
        for spec in specs:
            ip, default_host_port, container_port = spec.split(":")
            host_port = SLOT.host_port(int(default_host_port) - DEFAULT_SHIFT)
            expected_ports.append(f"{ip}:{host_port}:{host_port}")
            expected_routes.append(f"{host_port}={name}:{container_port}")
    assert door["ports"] == expected_ports
    assert door["command"] == DOOR_COMMAND
    assert door["image"] == "agent-gateway"
    assert door["environment"] == [f"{DOOR_ROUTES_ENV}={','.join(expected_routes)}", f"{DOOR_TOKEN_ENV}={TOKEN}"]
    assert list(door["networks"]) == ["env-network"]


def test_the_slots_compose_passes_its_own_wall_check(slot):
    assert slot_compose_problems(slot, SLOT) == []


@pytest.mark.parametrize(("change", "problem"), [
    (lambda s: s["gateway"].update(privileged=True), "gateway sets privileged"),
    (lambda s: s["gateway"].update(cap_add=["NET_ADMIN"]), "gateway sets cap_add"),
    (lambda s: s["gateway"].update(devices=["/dev/kvm"]), "gateway sets devices"),
    (lambda s: s["gateway"].update(network_mode="host"), "gateway sets network_mode"),
    (lambda s: s["gateway"].update(pid="host"), "gateway sets pid"),
    (lambda s: s["gateway"].update(ipc="host"), "gateway sets ipc"),
    (lambda s: s["gateway"].update(userns_mode="host"), "gateway sets userns_mode"),
    (lambda s: s["gateway"].update(security_opt=["seccomp=unconfined"]), "gateway sets security_opt"),
    (lambda s: s["gateway"].update(runtime="runc"), "gateway runs under 'runc'"),
    (lambda s: s["gateway"].update(ports=["18765:18765"]), "gateway publishes ports"),
    (lambda s: s["gateway"]["volumes"].append("/var/run/docker.sock:/var/run/docker.sock"), "docker socket"),
    (lambda s: s["gateway"]["volumes"].append({"type": "bind", "source": "/run/docker.sock", "target": "/s"}), "docker socket"),
    (lambda s: s["gateway"]["volumes"].append("/etc:/host-etc:ro"), "bind-mounts /etc"),
    (lambda s: s["gateway"]["volumes"].append("../s4:/other"), "bind-mounts ../s4"),
    (lambda s: s["gateway"]["volumes"].append("~/x:/x"), "bind-mounts ~/x"),
    (lambda s: s["gateway"]["volumes"].append({"type": "bind", "source": "/app", "target": "/a"}), "bind-mounts /app"),
    (lambda s: s["gateway"]["volumes"].append("$HOME/x:/x"), "Compose would fill in"),
    (lambda s: s["gateway"]["volumes"].append("./${OTHER}:/x"), "Compose would fill in"),
    (lambda s: s["gateway"]["volumes"].append({"type": "bind", "source": "./$X", "target": "/x"}), "Compose would fill in"),
    (lambda s: s["gateway"]["volumes"].append({"type": "npipe", "source": "x", "target": "/x"}), "mounts a 'npipe'"),
    (lambda s: s["gateway"].update(env_file=["/etc/environment"]), "gateway sets env_file"),
    (lambda s: s["gateway"].update(env_file=[f"{SLOT.app_dir}/../s4/.env"]), "gateway sets env_file"),
    (lambda s: s["gateway"].update(extends={"file": "/other/compose.yml", "service": "x"}), "gateway sets extends"),
    (lambda s: s["gateway"].update(build={"context": "/"}), "gateway sets build"),
    (lambda s: s["gateway"].update(cgroup="host"), "gateway sets cgroup"),
    (lambda s: s["gateway"].update(gpus="all"), "gateway sets gpus"),
    (lambda s: s["gateway"].update(deploy={"resources": {"reservations": {"devices": [{"capabilities": ["gpu"]}]}}}),
     "gateway sets deploy"),
    (lambda s: s["gateway"].update(sysctls={"net.ipv4.ip_forward": 1}), "gateway sets sysctls"),
    (lambda s: s["gateway"].update(volumes_from=["servicedb"]), "gateway sets volumes_from"),
    (lambda s: s["gateway"].update(configs=["c"]), "gateway sets configs"),
    (lambda s: s["gateway"].update(secrets=["s"]), "gateway sets secrets"),
    (lambda s: s["gateway"].pop("runtime"), "gateway runs under None"),
    (lambda s: s["gateway"].update(cgroup_parent="/agentenv-slots/s4"), "gateway runs in cgroup '/agentenv-slots/s4'"),
    (lambda s: s["gateway"].update(cgroup_parent="/"), "gateway runs in cgroup '/'"),
    (lambda s: s["gateway"].pop("cgroup_parent"), "gateway runs in cgroup None"),
])
def test_the_wall_check_refuses_whatever_would_reach_past_the_slot(slot, change, problem):
    broken = copy.deepcopy(slot)
    change(broken["services"])
    assert any(problem in found for found in slot_compose_problems(broken, SLOT))


@pytest.mark.parametrize(("key", "value"), [
    ("include", ["/other/compose.yml"]),
    ("configs", {"c": {"file": "/etc/shadow"}}),
    ("secrets", {"s": {"file": "../s4/secret"}}),
])
def test_the_wall_check_refuses_a_top_level_key_that_reads_a_file_from_the_box(slot, key, value):
    broken = copy.deepcopy(slot)
    broken[key] = value
    assert f"the file sets {key}" in slot_compose_problems(broken, SLOT)


@pytest.mark.parametrize("mount", ["logs:/var/log", {"type": "volume", "source": "logs", "target": "/var/log"}])
@pytest.mark.parametrize("config", [
    {"driver_opts": {"type": "none", "o": "bind", "device": "/etc"}},
    {"driver_opts": {"device": "/var/run"}},
    {"name": "aes4_logs"},
    {"external": True},
])
def test_the_wall_check_refuses_a_named_volume_with_any_settings(slot, mount, config):
    broken = copy.deepcopy(slot)
    broken["services"]["gateway"]["volumes"].append(mount)
    broken["volumes"] = {"logs": config}
    assert any(found.startswith("volume logs sets") for found in slot_compose_problems(broken, SLOT))


@pytest.mark.parametrize(("change", "problem"), [
    pytest.param(lambda n: n["env-network"]["ipam"]["config"][0].update(subnet=str(slot_networks(4).env)),
                 "network env-network isn't one of the slot's own", id="another slot's subnet"),
    pytest.param(lambda n: n["website-network"]["driver_opts"].update({"com.docker.network.bridge.name": "br-x"}),
                 "network website-network isn't one of the slot's own", id="a bridge outside the walls"),
    pytest.param(lambda n: n["env-network"]["driver_opts"].update({"com.docker.network.bridge.name": slot_bridges(4).env}),
                 "network env-network isn't one of the slot's own", id="another slot's bridge"),
    pytest.param(lambda n: n["env-network"].update(enable_ipv6=True), "network env-network isn't", id="ipv6"),
    pytest.param(lambda n: n["env-network"].update(external=True), "network env-network isn't", id="external"),
    pytest.param(lambda n: n["env-network"].pop("driver_opts"), "network env-network isn't", id="no bridge name"),
    pytest.param(lambda n: n.update(other={"driver": "bridge"}), "network other isn't one of the slot's own",
                 id="a network of its own"),
])
def test_the_wall_check_refuses_any_network_but_the_slots_own(slot, change, problem):
    broken = copy.deepcopy(slot)
    change(broken["networks"])
    assert problem in "; ".join(slot_compose_problems(broken, SLOT))


@pytest.mark.parametrize("networks", [None, [], ["default"], ["env-network", "other"]],
                         ids=["unset", "empty", "default", "one more"])
def test_the_wall_check_refuses_a_service_on_any_network_but_the_slots_own(slot, networks):
    broken = copy.deepcopy(slot)
    broken["services"]["gateway"]["networks"] = networks
    assert any(found.startswith("gateway is on") for found in slot_compose_problems(broken, SLOT))


def test_named_and_anonymous_volumes_and_binds_inside_the_slots_dir_pass(slot):
    fine = copy.deepcopy(slot)
    fine["services"]["gateway"]["volumes"] += ["logs:/var/log", "./data:/data", f"{SLOT.app_dir}/x:/x",
                                               "/var/lib/postgresql/data", {"type": "tmpfs", "target": "/tmp"},
                                               {"type": "volume", "source": "logs", "target": "/l"}]
    fine["volumes"] = {"logs": None}
    assert slot_compose_problems(fine, SLOT) == []


def test_a_slot_compose_needs_a_slot_layout_and_a_token():
    with pytest.raises(ValueError, match="for_slot"):
        slot_compose(render(), DEFAULT_STACK_LAYOUT, door_image="gw", door_token=TOKEN)
    with pytest.raises(ValueError, match="needs a token"):
        render(stack_layout=SLOT, door_token=None)


@pytest.mark.parametrize("host_port, problem", [
    (lambda port: port - 18000, "below the slot's ports"),
    (lambda port: port + 50000, "outside 1-65535"),
    (lambda port: port + 2000, "another slot's gateway port"),
], ids=["under-its-window", "past-65535", "onto-slot-1s-gateway"])
def test_a_slot_never_publishes_a_port_outside_its_own(host_port, problem):
    with pytest.raises(ValueError, match=problem):
        render(stack_layout=SLOT, door_token=TOKEN, host_port=host_port)


def test_a_stack_whose_ports_would_land_on_each_other_in_two_slots_is_refused():
    relay = SidecarConfig(environment_name="relay", image_artifact=_Image("ecr/relay:1.0.4"), container_port=8000,
                          host_port=17768)
    clashing = SidecarConfig(environment_name="mirror", image_artifact=_Image("ecr/relay:1.0.4"), container_port=8000,
                             host_port=18768)
    with pytest.raises(ValueError, match=r"\[\[21768, 22768\]\].*multiple of 1000"):
        render(sidecars=[relay, clashing], stack_layout=SLOT, door_token=TOKEN, host_port=SLOT.host_port)


def test_a_slot_mounts_the_boxs_ipv4_resolvers():
    assert slot_resolv_conf("search x\nnameserver 172.21.0.1\nnameserver fd00::1\n") == "nameserver 172.21.0.1\n"
    with pytest.raises(ValueError):
        slot_resolv_conf("nameserver fd00::1\n")


def test_a_slot_reads_each_dollar_as_written_not_from_the_boxs_environment():
    servers = [MCPServerConfig(image="mcp-slack", environment_name="slack",
                               extra_env_vars={"HOME_DIR": "$HOME", "BRACED": "${SECRET}", "PRICE": "$$5"})]
    sidecars = [SidecarConfig(environment_name="relay", image_artifact=_Image("ecr/relay:1.0.4"), container_port=8000,
                              host_port=18768, env={"RELAY_URL": "http://x/$path"})]
    default = yaml.safe_load(render(mcp_servers=servers, sidecars=sidecars))
    slot = yaml.safe_load(render(mcp_servers=servers, sidecars=sidecars, stack_layout=SLOT, door_token=TOKEN,
                                 host_port=SLOT.host_port))

    assert {"HOME_DIR=$HOME", "BRACED=${SECRET}", "PRICE=$$5"} <= set(default["services"]["slack"]["environment"])
    assert {"HOME_DIR=$$HOME", "BRACED=$${SECRET}", "PRICE=$$5"} <= set(slot["services"]["slack"]["environment"])
    assert "RELAY_URL=http://x/$$path" in slot["services"]["relay"]["environment"]
    probes = [(name, service["healthcheck"]["test"]) for name, service in default["services"].items()
              if "$$1" in str(service.get("healthcheck"))]
    assert probes and all(slot["services"][name]["healthcheck"]["test"] == test for name, test in probes)


def test_a_slot_keeps_service_names_yaml_would_read_as_a_bool_or_a_number():
    servers = [MCPServerConfig(image="mcp-slack", environment_name=name) for name in ("on", "off", "123")]
    doc = yaml.load(render(mcp_servers=servers, stack_layout=SLOT, door_token=TOKEN, host_port=SLOT.host_port),
                    Loader=yaml.BaseLoader)

    assert {"on", "off", "123"} <= doc["services"].keys()
    assert all(isinstance(name, str) for name in doc["services"])
    hosts = {entry.split(":")[0] for entry in doc["services"]["on"]["extra_hosts"]}
    assert {"off", "123"} <= hosts


def test_a_slot_keeps_a_depends_on_list_naming_such_a_service():
    compose = yaml.safe_dump({"services": {
        "on": {"image": "a", "networks": ["env-network"]},
        "app": {"image": "b", "networks": ["env-network"], "depends_on": ["on"]},
    }}).replace("- 'on'", "- on").replace("'on':", "on:")
    doc = yaml.load(slot_compose(compose, SLOT, door_image="gw", door_token=TOKEN), Loader=yaml.BaseLoader)

    assert "on" in doc["services"]
    assert doc["services"]["app"]["depends_on"] == ["on"]
