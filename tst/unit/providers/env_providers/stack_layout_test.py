"""A gateway stack's layout in its sandbox: the default is the one stack a sandbox has always held, a slot is one of several."""

from __future__ import annotations

import fcntl
import functools
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from agent_env.env import snapshot_store
from agent_env.env.envs.service_db import DB_MCP_PORT, DB_WEB_PORT, ServiceDBConfig
from agent_env.env.gateway import AGENT_ENV_GATEWAY_MCP_PORT
from agent_env.env.gateway.constants import SLOT_TOKEN_HEADER
from agent_env.providers.env_providers.env_gateway_provider import (
    EnvironmentGatewayProvider,
    MCPServerConfig,
    SidecarConfig,
)
from agent_env.providers.env_providers.shared_box_slot import TEARDOWN_RETRIES, tear_down_slot
from agent_env.providers.env_providers import stack_layout
from agent_env.providers.env_providers.slot_compose import DOOR_SERVICE_NAME
from agent_env.providers.env_providers.stack_layout import DEFAULT_STACK_LAYOUT, StackLayout

SIDECAR_HOST_PORT = 9100


class _RecordingVm:
    """A VM sandbox that records every command and answers the ones a gateway deploy waits on.

    ``running`` holds the compose projects whose gateway is up, keyed ``None`` for the default (unnamed) project; ``docker ps``
    lists a gateway container for each of them, as it would on a VM shared by several stacks.
    """

    type = "modal_vm"
    mode = "vm"
    sandbox_id = "vm-1"
    host_ips: tuple[str, ...] = ()
    extra_hosts: tuple[str, ...] = ()
    ON_THIS_MACHINE = False

    def __init__(self, exposed_ports: list[int], running: set[str | None], walls_verified: bool = False):
        self.exposed_ports = exposed_ports
        self.walls_verified = walls_verified
        self.capped = True
        self.tunnel_urls = {port: f"https://tunnel-{port}" for port in exposed_ports}
        self.running = running
        self.calls: list[tuple] = []

    def host_port(self, port: int) -> int:
        return port

    async def load_docker_images(self, images) -> None:
        self.calls.append(("load", tuple(i.image_name for i in images)))

    async def load_slot_images(self, images, layout) -> dict[str, str]:
        self.calls.append(("load slot", tuple(i.image_name for i in images)))
        return {image.image_name: f"{layout.slot_image_prefix}{n}:latest" for n, image in enumerate(images)}

    async def exec_script(self, script: str, *, max_retries: int = 0) -> str:
        self.calls.append(("script", script))
        return "cid-servicedb" if " ps -a -q " in script else ""

    async def write_secret_file(self, data: bytes, vm_path: str, *, max_retries: int = 0) -> None:
        self.calls.append(("write", (vm_path, data.decode())))

    async def exec_with_output(self, *args: str) -> tuple[int, str, str]:
        self.calls.append(("exec", args))
        if args[0] == "curl":
            return 0, "401" if self.walls_verified and "-H" not in args else "200", ""
        if args[0] == "cat" and args[1].endswith("/memory.max"):
            return (0, "1073741824\n50000 100000\n512\n", "") if self.capped else (1, "", "No such file or directory")
        if args == ("cat", "/etc/resolv.conf"):
            return 0, "nameserver 172.21.0.1\nnameserver fd00::1\n", ""
        if args == ("sudo", "docker", "ps"):
            return 0, "\n".join(f"{p or 'app'}-gateway-1" for p in self.running), ""
        if "--status" in args:
            project = args[args.index("-p") + 1] if "-p" in args else None
            return 0, "cid-gateway" if project in self.running else "", ""
        if args[-2:-1] == ("-q",):
            return 0, f"cid-{args[-1]}", ""
        return 0, "", ""


def _image(name: str) -> MagicMock:
    image = MagicMock()
    image.image_name = name
    image.load_problem.return_value = None
    return image


async def _deploy(running: set[str | None] = frozenset({None}), *, launch: bool = False,
                  **layout) -> tuple[_RecordingVm, object, EnvironmentGatewayProvider]:
    """One VM gateway deploy (an MCP server, local Postgres with pgweb and db-mcp, one sidecar) with every I/O faked;
    with ``launch``, deployed as ``deploy`` does, its tools then probed."""
    vms: list[_RecordingVm] = []

    async def create_vm(*, exposed_ports, **_):
        vms.append(_RecordingVm(exposed_ports, set(running)))
        return vms[-1]

    sandbox_provider = MagicMock(ON_THIS_MACHINE=False, SUPPORTED_SANDBOX_MODES=("vm",))
    sandbox_provider.create_vm = create_vm
    sandbox_provider.links = (sandbox_provider,)
    gateway_env = MagicMock()
    gateway_env.docker_image_artifact = _image("agent-gateway")
    db_env = MagicMock()
    db_env.to_config.return_value = ServiceDBConfig(db_image="postgres", db_web_image="pgweb", db_mcp_image="db-mcp")
    db_env.db_docker_image_artifact = _image("postgres")
    db_env.db_web_docker_image_artifact = _image("pgweb")
    db_env.db_mcp_docker_image_artifact = _image("db-mcp")
    db_env.images = [db_env.db_docker_image_artifact, db_env.db_web_docker_image_artifact, db_env.db_mcp_docker_image_artifact]
    config = MagicMock(default_gateway_env_id="gw-id", default_service_db_env_id="db-id")

    gp = EnvironmentGatewayProvider()
    gp._wait_for_tunnel = AsyncMock(return_value={"name": "crm"})
    gp._refuse_tool_name_clashes = AsyncMock()
    with patch("agent_env.env.env.Env.get", side_effect=lambda env_id, *a, **k: gateway_env if env_id == "gw-id" else db_env), \
         patch("agent_env.config.get_config", return_value=config), \
         patch("agent_env.providers.env_providers.env_gateway_provider.asyncio.sleep", AsyncMock()):
        if layout.get("stack_layout", DEFAULT_STACK_LAYOUT).is_slot:
            layout.setdefault("slot_owner", "booking-1")
        deploy = functools.partial(gp._launch, env_id="crm") if launch else gp._deploy_gateway
        result = await deploy(
            sandbox_provider,
            state_instance=None,
            mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
            mcp_server_images=[_image("mcp-slack")],
            sidecars=[SidecarConfig(environment_name="probe", image_artifact=_image("probe"), container_port=80, host_port=SIDECAR_HOST_PORT)],
            mcp_server_name="crm",
            **layout,
        )
    return (vms[0] if vms else layout["existing_sandbox"]), result, gp


def _scripts(vm: _RecordingVm) -> list[str]:
    return [c[1] for c in vm.calls if c[0] == "script"]


def _written(vm: _RecordingVm) -> list[tuple[str, str]]:
    return [c[1] for c in vm.calls if c[0] == "write"]


def _execs(vm: _RecordingVm) -> list[tuple]:
    return [c[1] for c in vm.calls if c[0] == "exec" and c[1][0] != "curl"]


@pytest.mark.asyncio
async def test_default_deploy_runs_todays_commands_on_todays_paths_and_ports():
    vm, result, _ = await _deploy()

    assert vm.exposed_ports == [AGENT_ENV_GATEWAY_MCP_PORT, SIDECAR_HOST_PORT]
    scripts = _scripts(vm)
    assert scripts[0] == "mkdir -p /app"
    (init, _), (path, compose) = _written(vm)
    assert (init, path) == ("/app/init-schemas.sql", "/app/docker-compose.yml")
    assert f'"{AGENT_ENV_GATEWAY_MCP_PORT}:{AGENT_ENV_GATEWAY_MCP_PORT}"' in compose
    assert f'"{SIDECAR_HOST_PORT}:80"' in compose
    assert scripts[1:] == ["cd /app && docker compose up -d"]
    execs = _execs(vm)
    assert ("sudo", "docker", "ps") in execs
    for service in ("gateway", "pgweb", "db-mcp"):
        assert ("sudo", "docker", "compose", "-f", "/app/docker-compose.yml", "ps", "-a", "-q", service) in execs
    assert not any("-p" in e or "--status" in e for e in execs)
    assert result.gateway_url == f"https://tunnel-{AGENT_ENV_GATEWAY_MCP_PORT}"
    assert f'"{DB_WEB_PORT}:' not in compose and f'"{DB_MCP_PORT}:' not in compose
    assert result.door_token is None
    assert not any("-H" in c[1] for c in vm.calls if c[0] == "exec" and c[1][0] == "curl")
    assert ("cat", "/etc/resolv.conf") not in execs
    assert [c[0] for c in vm.calls if c[0].startswith("load")] == ["load"]


@pytest.mark.asyncio
async def test_every_slot_deploy_draws_a_new_door_token():
    tokens = []
    for _ in range(2):
        _, result, _ = await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=_walled_vm({None, "s1"}))
        tokens.append(result.door_token)
    assert all(len(token) >= 43 for token in tokens)
    assert tokens[0] != tokens[1]


SLOT_1_PORTS = [p + 2000 for p in (AGENT_ENV_GATEWAY_MCP_PORT, SIDECAR_HOST_PORT)]


def _walled_vm(running: set[str | None], ports: list[int] = SLOT_1_PORTS) -> _RecordingVm:
    return _RecordingVm(ports, running, walls_verified=True)


@pytest.mark.asyncio
async def test_slot_deploy_uses_its_own_dir_project_and_host_ports():
    slot = StackLayout.for_slot(1)
    vm = _walled_vm({None, "s1"})
    _, result, gp = await _deploy(stack_layout=slot, existing_sandbox=vm)

    scripts = _scripts(vm)
    assert scripts[0] == "mkdir -p /app/s1"
    (resolv, resolv_conf), (init, _), (path, compose) = _written(vm)
    assert (resolv, resolv_conf) == ("/app/s1/resolv.conf", "nameserver 172.21.0.1\n")
    assert (init, path) == ("/app/s1/init-schemas.sql", "/app/s1/docker-compose.yml")
    services = yaml.safe_load(compose)["services"]
    assert [name for name, service in services.items() if "ports" in service] == [DOOR_SERVICE_NAME]
    shifted = [p + 2000 for p in (AGENT_ENV_GATEWAY_MCP_PORT, SIDECAR_HOST_PORT)]
    assert services[DOOR_SERVICE_NAME]["ports"] == [f"{p}:{p}" for p in shifted]
    assert f"MCP_PORT={AGENT_ENV_GATEWAY_MCP_PORT}" in compose
    assert scripts[1:] == ["cd /app/s1 && docker compose -p s1 up -d"]
    door = {SLOT_TOKEN_HEADER: result.door_token}
    curl = next(c[1] for c in vm.calls if c[0] == "exec" and c[1][0] == "curl")
    assert curl[curl.index("-H") + 1] == f"{SLOT_TOKEN_HEADER}: {result.door_token}"
    assert gp._wait_for_tunnel.await_args.kwargs["headers"] == door
    assert gp._refuse_tool_name_clashes.await_args.kwargs["headers"] == door
    compose_ps = ("sudo", "docker", "compose", "-f", "/app/s1/docker-compose.yml", "-p", "s1", "ps")
    assert (*compose_ps, "--status", "running", "-q", "gateway") in _execs(vm)
    assert (*compose_ps, "-a", "-q", "gateway") in _execs(vm)
    assert ("sudo", "docker", "ps") not in _execs(vm)
    assert result.gateway_url == f"https://tunnel-{AGENT_ENV_GATEWAY_MCP_PORT + 2000}"
    assert gp.stack_layout == slot


@pytest.mark.asyncio
async def test_a_slot_runs_every_service_from_the_tags_its_own_load_gave_its_images():
    vm = _walled_vm({None, "s1"})
    await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=vm)

    (_, loaded), = [c for c in vm.calls if c[0].startswith("load")]
    assert [c[0] for c in vm.calls if c[0].startswith("load")] == ["load slot"]
    tags = {name: f"agentenv-slot-image/s1-{n}:latest" for n, name in enumerate(loaded)}
    services = yaml.safe_load(_written(vm)[-1][1])["services"]
    assert {service["image"] for service in services.values()} <= set(tags.values())
    assert services[DOOR_SERVICE_NAME]["image"] == services["gateway"]["image"] == tags["agent-gateway"]


@pytest.mark.asyncio
async def test_a_slot_is_never_deployed_on_a_new_vm():
    with pytest.raises(ValueError, match="walls between slots are verified"):
        await _deploy(stack_layout=StackLayout.for_slot(1))


@pytest.mark.asyncio
async def test_a_slot_is_never_deployed_on_a_vm_whose_walls_are_not_verified():
    vm = _RecordingVm(SLOT_1_PORTS, {"s1"})
    with pytest.raises(ValueError, match="walls between slots are verified"):
        await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=vm)
    assert vm.calls == []


def test_only_a_modal_vm_sandbox_can_have_verified_walls():
    import importlib
    import pkgutil

    import agent_env.providers.sandbox_providers as package
    from agent_env.providers.sandbox_providers.sandbox import Sandbox

    for module in pkgutil.walk_packages(package.__path__, f"{package.__name__}.", onerror=lambda _: None):
        try:
            importlib.import_module(module.name)
        except ImportError:
            continue
    subclasses, pending = [], [Sandbox]
    while pending:
        subclasses += (children := pending.pop().__subclasses__())
        pending += children
    assert subclasses
    ours = [c for c in subclasses if c.__module__.startswith(package.__name__)]
    assert [c.__name__ for c in ours if "walls_verified" in vars(c)] == ["ModalVmSandbox"]


def test_a_provider_subclass_that_skips_init_keeps_the_default_layout():
    class Skips(EnvironmentGatewayProvider):
        def __init__(self):
            pass

    assert Skips().stack_layout == DEFAULT_STACK_LAYOUT


@pytest.mark.asyncio
async def test_slot_deploy_is_not_satisfied_by_another_stacks_gateway():
    with pytest.raises(RuntimeError, match="Gateway container not running"):
        await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=_walled_vm({None, "s0"}))


@pytest.mark.asyncio
async def test_slot_deploy_on_a_vm_not_exposing_its_ports_names_the_missing_port():
    vm = _walled_vm({"s1"}, [AGENT_ENV_GATEWAY_MCP_PORT, DB_WEB_PORT, DB_MCP_PORT])
    with pytest.raises(RuntimeError, match=f"no tunnel for slot port {AGENT_ENV_GATEWAY_MCP_PORT + 2000}"):
        await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=vm)


@pytest.mark.asyncio
async def test_slot_commands_after_deploy_stay_in_the_slot():
    vm = _walled_vm({"s1"})
    _, _, gp = await _deploy(stack_layout=StackLayout.for_slot(1), existing_sandbox=vm)
    gp._sandbox = vm
    vm.calls.clear()

    await gp.read_trajectory(vm)
    await gp.install_changelog_triggers("slack")
    await gp._down_services(vm)

    slot_compose = ("sudo", "docker", "compose", "-f", "/app/s1/docker-compose.yml", "-p", "s1")
    assert _execs(vm)[0] == (*slot_compose, "ps", "-a", "-q", "gateway")
    assert _execs(vm)[-2][: len(slot_compose) + 3] == (*slot_compose, "exec", "-T", "servicedb")
    assert _execs(vm)[-1] == (*slot_compose, "ps", "-a", "--format", "json")


@pytest.mark.asyncio
async def test_a_slot_snapshot_is_refused_before_anything_runs_on_the_box():
    vm = _RecordingVm([], set())

    with pytest.raises(NotImplementedError, match="slot s0 of a shared box"):
        await snapshot_store._snapshot_servicedb(vm, "env1", "uni1", lambda *a: None, layout=StackLayout.for_slot(0))

    assert vm.calls == []


async def _snapshot_image_commands(layout: StackLayout) -> list[str]:
    vm = _RecordingVm([], set())
    object_store = MagicMock()
    object_store.signed_put_url.return_value = "https://put"
    config = MagicMock(get_object_store_for=lambda _env_id: object_store, get_artifact_key_prefix=lambda: "")
    with patch.object(snapshot_store, "get_config", return_value=config):
        await snapshot_store._snapshot_servicedb(vm, "env1", "uni1", lambda *a: None, layout=layout)
    return [s for s in _scripts(vm) if s.startswith(("docker build", "docker save")) or "docker rmi" in s]


@pytest.mark.asyncio
async def test_default_snapshot_image_tag_is_unchanged():
    build, save, rmi = await _snapshot_image_commands(DEFAULT_STACK_LAYOUT)
    assert build == "docker build --platform linux/amd64 -t env-snapshot-env1-uni1 /tmp/snapshot-build"
    assert save.startswith("docker save env-snapshot-env1-uni1 |")
    assert rmi.endswith("docker rmi env-snapshot-env1-uni1")


def test_default_layout_is_the_single_stack_paths_and_ports():
    assert DEFAULT_STACK_LAYOUT.compose_command == "docker compose -f /app/docker-compose.yml"
    assert DEFAULT_STACK_LAYOUT.compose_command_from_app_dir == "docker compose"
    assert DEFAULT_STACK_LAYOUT.artifact_staging_dir == "/app/_artifact_staging"
    assert DEFAULT_STACK_LAYOUT.scratch_path("pgdata") == "/tmp/pgdata"
    assert DEFAULT_STACK_LAYOUT.host_port(AGENT_ENV_GATEWAY_MCP_PORT) == AGENT_ENV_GATEWAY_MCP_PORT


def test_slots_get_disjoint_host_port_blocks_from_the_default_and_each_other():
    ports = (AGENT_ENV_GATEWAY_MCP_PORT, DB_WEB_PORT, DB_MCP_PORT)
    layouts = [DEFAULT_STACK_LAYOUT, *(StackLayout.for_slot(i) for i in range(8))]
    published = [layout.host_port(p) for layout in layouts for p in ports]
    assert len(set(published)) == len(published)


def test_for_slot_derives_its_project_dir_scratch_and_ports_from_the_index():
    slot = StackLayout.for_slot(3)
    assert slot.compose_project == "s3"
    assert slot.compose_command == "docker compose -f /app/s3/docker-compose.yml -p s3"
    assert slot.artifact_staging_dir == "/app/s3/_artifact_staging"
    assert slot.scratch_path("pgdata") == "/tmp/s3-pgdata"
    assert slot.host_port(AGENT_ENV_GATEWAY_MCP_PORT) == AGENT_ENV_GATEWAY_MCP_PORT + 4000


def test_for_slot_rejects_a_negative_index():
    with pytest.raises(ValueError):
        StackLayout.for_slot(-1)


def test_slot_45_is_the_highest_whose_gateway_port_fits():
    assert StackLayout.for_slot(45).host_port(AGENT_ENV_GATEWAY_MCP_PORT) <= 65535
    with pytest.raises(ValueError):
        StackLayout.for_slot(46).host_port(AGENT_ENV_GATEWAY_MCP_PORT)


@pytest.mark.parametrize("project", ["", "S0", "-s0", "s 0", "s/0", "app"])
def test_layout_rejects_a_bad_project_or_the_default_stacks_implicit_one(project):
    with pytest.raises(ValueError):
        StackLayout(app_dir="/app/x", compose_project=project)


@pytest.mark.parametrize("app_dir", ["app", "/app/../etc", "/app/x;rm -rf /", "/app/$(id)", "/app/a b", "/app/'x'"])
def test_layout_rejects_an_app_dir_unsafe_in_a_shell_script(app_dir):
    with pytest.raises(ValueError):
        StackLayout(app_dir=app_dir)


@pytest.mark.parametrize("scratch_prefix", ["tmp/", "/tmp/$x-", "/tmp/a b-", "/tmp/x;", "/tmp/../"])
def test_layout_rejects_a_scratch_prefix_unsafe_in_a_shell_script(scratch_prefix):
    with pytest.raises(ValueError):
        StackLayout(scratch_prefix=scratch_prefix)


@pytest.mark.parametrize("offset", [-1000, 1, 999])
def test_layout_rejects_an_offset_off_the_slot_stride(offset):
    with pytest.raises(ValueError):
        StackLayout(host_port_offset=offset)


def test_host_port_rejects_a_shift_past_the_port_range():
    with pytest.raises(ValueError):
        StackLayout.for_slot(60).host_port(AGENT_ENV_GATEWAY_MCP_PORT)


@pytest.mark.parametrize("changes", [
    {"app_dir": "/app/s0"}, {"host_port_offset": 1000}, {"scratch_prefix": "/tmp/s0-"},
])
def test_a_layout_that_differs_from_the_default_must_name_its_project(changes):
    with pytest.raises(ValueError, match="must name its compose project"):
        StackLayout(**changes)


def test_only_a_named_project_makes_a_slot():
    assert not DEFAULT_STACK_LAYOUT.is_slot
    assert StackLayout.for_slot(0).is_slot


@pytest.mark.parametrize("index", [0, 3, 45])
def test_a_slot_layout_comes_back_the_same_from_its_record(index):
    layout = StackLayout.for_slot(index)
    assert StackLayout.from_record(layout.to_record()) == layout


def test_the_default_stack_records_nothing_and_a_record_without_a_layout_is_the_default():
    assert DEFAULT_STACK_LAYOUT.to_record() is None
    assert StackLayout.from_record(None) is DEFAULT_STACK_LAYOUT


@pytest.mark.parametrize("data", [
    "s1",
    {"app_dir": "/app/s1", "compose_project": "s1", "host_port_offset": 2000},
    {**StackLayout.for_slot(1).to_record(), "extra": 1},
    {**StackLayout.for_slot(1).to_record(), "host_port_offset": True},
    {**StackLayout.for_slot(1).to_record(), "host_port_offset": "2000"},
    {**StackLayout.for_slot(1).to_record(), "app_dir": "/app/../etc"},
    {"app_dir": "/app", "compose_project": None, "host_port_offset": 0, "scratch_prefix": "/tmp/"},
])
def test_a_damaged_recorded_layout_is_refused_rather_than_read_as_the_default_stack(data):
    with pytest.raises((ValueError, TypeError)):
        StackLayout.from_record(data)


def test_the_default_stack_is_never_torn_down_on_its_own():
    with pytest.raises(ValueError, match="default stack"):
        DEFAULT_STACK_LAYOUT.teardown_script


@pytest.mark.parametrize("layout", [
    StackLayout(compose_project="s1"),
    StackLayout(app_dir="/app/s2", compose_project="s1", scratch_prefix="/tmp/s1-"),
    StackLayout(app_dir="/app/s1", compose_project="s1", scratch_prefix="/tmp/"),
    StackLayout(app_dir="/app/s1", compose_project="s1", scratch_prefix="/tmp/s1"),
    StackLayout(app_dir="/app/s1-x", compose_project="s1-x", scratch_prefix="/tmp/s1-x-", host_port_offset=2000),
    StackLayout(app_dir="/app/s1", compose_project="s1", scratch_prefix="/tmp/s1-", host_port_offset=5000),
    StackLayout(app_dir="/app/web", compose_project="web", scratch_prefix="/tmp/web-", host_port_offset=1000),
    StackLayout(app_dir="/app/s01", compose_project="s01", scratch_prefix="/tmp/s01-", host_port_offset=2000),
])
def test_a_slot_layout_not_made_by_for_slot_is_never_torn_down(layout):
    with pytest.raises(ValueError, match="for_slot"):
        layout.teardown_script


def test_a_slots_teardown_names_only_its_own_project_dir_and_scratch_files():
    script = StackLayout.for_slot(7).teardown_script
    assert script.count("label=com.docker.compose.project=s7") == 3
    assert script.splitlines()[-2:] == ["rm -rf /app/s7 /tmp/s7-*", "rm -rf /var/lib/agentenv-slots/claimed/s7/lease"]


_TEARDOWN_DOCKER = """#!/bin/sh
case "$1 $2" in
  "network ls") echo "gone-net live-net" ;;
  "network rm") [ "$3" = live-net ] && [ "$KEEPS" != 1 ] ;;
  "network inspect") [ "$3" = live-net ] ;;
  "images --format") [ "$5" = "reference=agentenv-slot-image/s7-*" ] && echo "$SLOT_TAGS" ;;
  "rmi "*) echo "$2" >> "$UNTAGGED"; [ "$2" != "$GONE_TAG" ] && [ "$KEEPS_TAG" != 1 ] ;;
  "image inspect") [ "$3" != "$GONE_TAG" ] ;;
esac
"""


@pytest.mark.parametrize("keeps, ok", [(False, True), (True, False)], ids=["removed", "still-there"])
def test_a_slot_teardown_counts_a_network_already_gone_as_removed_but_not_one_still_there(tmp_path, monkeypatch, keeps,
                                                                                         ok):
    env = {**_teardown_env(tmp_path, monkeypatch), "KEEPS": "1" if keeps else "0", "UNTAGGED": str(tmp_path / "untagged")}

    ran = subprocess.run(["bash", "-c", StackLayout.for_slot(7).teardown_script], env=env, capture_output=True)

    assert (ran.returncode == 0) is ok


def _teardown_env(tmp_path, monkeypatch) -> dict[str, str]:
    """An environment for running a slot teardown on this machine: the fake docker, an ``rm`` that only logs its
    arguments to ``$RM_LOG`` when set, a ``flock`` that locks the shell's fd as util-linux's does, and the slots'
    claim dirs under ``tmp_path``."""
    monkeypatch.setattr(stack_layout, "CLAIMED_SLOTS_DIR", str(tmp_path / "claimed"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "docker": _TEARDOWN_DOCKER,
        "rm": '#!/bin/sh\n[ -z "$RM_LOG" ] || echo "$@" >> "$RM_LOG"\n',
        "flock": f"#!{sys.executable}\nimport fcntl, sys\nfcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX)\n",
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return {"PATH": f"{bin_dir}:/usr/bin:/bin"}


def test_a_claimless_teardown_waits_for_a_claim_in_progress_and_leaves_its_lease_until_then(tmp_path, monkeypatch):
    env = {**_teardown_env(tmp_path, monkeypatch), "UNTAGGED": str(tmp_path / "untagged"),
           "RM_LOG": str(tmp_path / "rm.log")}
    slot = StackLayout.for_slot(7)
    Path(slot.claim_dir).mkdir(parents=True)

    with open(slot.claim_lock, "w") as claim_in_progress:
        fcntl.flock(claim_in_progress, fcntl.LOCK_EX)
        teardown = subprocess.Popen(["bash", "-c", slot.teardown_script], env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
        time.sleep(1)
        assert teardown.poll() is None
        assert not (tmp_path / "rm.log").exists()

    assert teardown.wait(timeout=30) == 0
    assert f"{slot.claim_dir}/lease" in (tmp_path / "rm.log").read_text()


def _untag(tmp_path, monkeypatch, **env) -> tuple[int, list[str]]:
    """Run slot 7's teardown against a fake docker whose ``images`` lists ``SLOT_TAGS`` for slot 7's prefix only."""
    untagged = tmp_path / "untagged"
    env = {**_teardown_env(tmp_path, monkeypatch), "UNTAGGED": str(untagged), **env}
    ran = subprocess.run(["bash", "-c", StackLayout.for_slot(7).teardown_script], capture_output=True, env=env)
    return ran.returncode, untagged.read_text().split() if untagged.exists() else []


SLOT_7_TAGS = "agentenv-slot-image/s7-aa:latest agentenv-slot-image/s7-bb:latest"


def test_a_slot_teardown_removes_the_tags_its_loads_gave_its_images(tmp_path, monkeypatch):
    assert _untag(tmp_path, monkeypatch, SLOT_TAGS=SLOT_7_TAGS) == (0, SLOT_7_TAGS.split())


def test_a_slot_teardown_counts_a_tag_already_gone_as_removed_but_not_one_still_there(tmp_path, monkeypatch):
    (tmp_path / "gone").mkdir()
    (tmp_path / "kept").mkdir()
    assert _untag(tmp_path / "gone", monkeypatch, SLOT_TAGS=SLOT_7_TAGS, GONE_TAG="agentenv-slot-image/s7-aa:latest")[0] == 0
    assert _untag(tmp_path / "kept", monkeypatch, SLOT_TAGS=SLOT_7_TAGS, KEEPS_TAG="1")[0] != 0


def test_a_slots_teardown_untags_only_images_under_its_own_prefix():
    assert StackLayout.for_slot(4).slot_image_prefix == "agentenv-slot-image/s4-"
    assert "reference=agentenv-slot-image/s4-*" in StackLayout.for_slot(4).teardown_script
    with pytest.raises(ValueError):
        DEFAULT_STACK_LAYOUT.slot_image_prefix


@pytest.mark.asyncio
async def test_tearing_down_a_slot_runs_its_script_on_the_vm_and_may_retry():
    vm = _RecordingVm([], set())
    vm.exec_script = AsyncMock(return_value="")
    await tear_down_slot(vm, StackLayout.for_slot(2))
    vm.exec_script.assert_awaited_once_with(StackLayout.for_slot(2).teardown_script, max_retries=TEARDOWN_RETRIES)


@pytest.mark.asyncio
async def test_a_failed_slot_teardown_raises_so_the_slot_is_never_counted_gone():
    vm = _RecordingVm([], set())
    vm.exec_script = AsyncMock(side_effect=RuntimeError("Script failed (exit 1)"))
    with pytest.raises(RuntimeError, match="exit 1"):
        await tear_down_slot(vm, StackLayout.for_slot(2))


@pytest.mark.asyncio
async def test_only_a_slot_on_a_vm_can_be_torn_down():
    vm = _RecordingVm([], set())
    with pytest.raises(ValueError, match="default stack"):
        await tear_down_slot(vm, DEFAULT_STACK_LAYOUT)
    vm.mode = "container"
    with pytest.raises(ValueError, match="only be on a VM"):
        await tear_down_slot(vm, StackLayout.for_slot(2))
    assert vm.calls == []
