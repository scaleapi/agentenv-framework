"""Computer driver envs written from a bundle's env folders: the driver's files stored with each version, its class read
where its own dependencies aren't installed, what it declares for each platform it supports, how a computer installs it
and reaches it, a new version when a file changes, refusals before any write, and a deploy that waits for a
computer."""

import json

import pytest
from agentenv_protocol.computer.platform import Platform

from agent_env.bundle import BundleError
from agent_env.bundle.installed import installed_bundles
from agent_env.bundle.materialize import materialize
from agent_env.bundle.plan import plan_bundle
from agent_env.bundle.resolve import resolve_bundle
from agent_env.bundle.run import dry_run_bundle
from agent_env.bundle import parse_bundle
from agent_env.env import Env
from agent_env.env.envs.computer import driver_env as computer_driver
from agent_env.env.envs.computer.driver_env import ComputerDriverEnv
from tst.unit.bundle._support import layout, plan_of

ROOT = "@local/~/desks"
DRIVER = '''import not_installed_here
from not_installed_here.input import Keyboard

from agentenv_protocol.computer import (ComputerDriverEnvironment, Display, capture, click, computer_driver, display,
                                        drag, press, scroll, type_text)

SHIFT = Keyboard.keysym("Shift_L")
print("loading the desk driver")


@computer_driver(name="desk", supports={supports})
class Desk(ComputerDriverEnvironment):
    buttons = {buttons}

    @display
    def size(self): return Display(10, 10)

    @capture
    def grab(self): return not_installed_here.grab()

    @click
    def click_at(self, x, y, button, count, modifiers): pass

    @drag
    def drag_along(self, path, button, duration_ms, modifiers): pass

    @scroll
    def scroll_at(self, x, y, direction, amount, modifiers): pass

    @type_text
    def type_in(self, text): pass

    @press
    def press_keys(self, keys): pass
'''
LINUX = [{"os": {"type": "linux", "display": ["x11"]}, "arch": ["amd64", "arm64"]}]
TOML = 'type = "computer_driver"\nmodule = "driver.py:Desk"\n'
SERVE = 'services = [{ name = "driver", command = "venv/bin/python -m agentenv_protocol.computer.serve driver.py:Desk" }]'
INSTALLED = (f'{TOML}port = 19000\n\n[install.linux]\nfiles = "linux"\npython = "requirements.txt"\n'
             'packages = { apt = ["xdotool", "libxtst6=2:1.2.3-1.1build1", "x11-utils/noble"] }\n'
             'sources = [{ apt = "https://ppa.example/ubuntu", suite = "noble", components = ["main"], key = "ppa.asc" }]\n'
             f'downloads = [{{ url = "https://example.com/tool", sha256 = "{"a" * 64}", to = "bin/tool", arch = "amd64" }}]\n'
             'run = [{ script = "setup.sh" }, { script = "profile.sh", scope = "session" }]\n'
             f'ports = [9000]\n{SERVE}\n')


@pytest.fixture
def bundle_dir(tmp_path, monkeypatch, local_stores, cli_routing):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / "desks"


def _bundle(root, toml=TOML, supports=LINUX, buttons=("left", "right"), **extra):
    return layout(root, {"envs/desk/env.toml": toml,
                         "envs/desk/driver.py": DRIVER.format(supports=supports, buttons=buttons), **extra,
                         "tasks/t.json": json.dumps([{"id": "agent", "type": "deploy_agent", "env_ids": ["desk"]}])})


def _run(root):
    return {done.write.id: (done.version, done.reused, done.reasons) for done in materialize(plan_of(root)).writes}


def _problems(root):
    with pytest.raises(BundleError) as caught:
        _run(root)
    return " ".join(caught.value.problems)


def test_a_driver_folder_is_written_with_its_files_and_what_its_class_declares(bundle_dir):
    _bundle(bundle_dir)

    first = _run(bundle_dir)
    env = Env.get(f"{ROOT}/desk")

    assert first[f"{ROOT}/desk"] == (1, False, ("new",))
    assert isinstance(env, ComputerDriverEnv) and env.module == "driver.py:Desk"
    assert sorted(env.files.file_artifact_ids) == ["driver.py"]
    declared = env.declaration
    assert declared.name == "desk" and declared.supports == LINUX
    assert [p.platform for p in declared.platforms] == [Platform(os="linux", arch="amd64", display="x11"),
                                                        Platform(os="linux", arch="arm64", display="x11")]
    linux = declared.platforms[0]
    assert "urn:agentenv:computer-exec/v1" in linux.provides and "urn:agentenv:computer-pointer/v1" not in linux.provides
    assert len(linux.tools) == 7 and linux.features["buttons"] == ["left", "right"]
    assert ComputerDriverEnv.from_dict(env.to_dict()).to_dict() == env.to_dict()


#: Lines a requirements file may have: none names another file of the folder.
REQUIREMENTS = ("# what the venv installs\nmss>=9,<11  # -r is fine in a comment\n"
                "--extra-index-url https://pypi.example/simple\n--find-links https://wheels.example/\n"
                "--find-links \\\n    https://mirror.example/wheels/\n"
                "xlib @ https://example.com/python_xlib-0.33-py2.py3-none-any.whl\n--require-hashes\n")


def test_a_driver_is_written_with_how_a_computer_installs_it_and_the_port_it_serves_on(bundle_dir):
    _bundle(bundle_dir, toml=INSTALLED, **{"envs/desk/linux/requirements.txt": REQUIREMENTS,
                                           "envs/desk/linux/ppa.asc": "key", "envs/desk/linux/setup.sh": "#!/bin/sh\n",
                                           "envs/desk/linux/profile.sh": "#!/bin/sh\n"})

    _run(bundle_dir)
    env = Env.get(f"{ROOT}/desk")

    install = env.install["linux"]
    assert (env.port, install.files, install.python, install.ports) == (19000, "linux", "requirements.txt", [9000])
    assert install.packages.apt == ["xdotool", "libxtst6=2:1.2.3-1.1build1", "x11-utils/noble"]
    assert [(source.apt, source.key) for source in install.sources] == [("https://ppa.example/ubuntu", "ppa.asc")]
    assert [(download.to, download.arch) for download in install.downloads] == [("bin/tool", "amd64")]
    assert [(run.script, run.scope) for run in install.run] == [("setup.sh", "system"), ("profile.sh", "session")]
    assert [(service.name, service.scope) for service in install.services] == [("driver", "session")]
    assert sorted(env.files.file_artifact_ids) == ["driver.py", "linux/ppa.asc", "linux/profile.sh",
                                                   "linux/requirements.txt", "linux/setup.sh"]
    assert ComputerDriverEnv.from_dict(env.to_dict()).to_dict() == env.to_dict()


def test_a_driver_is_written_again_only_when_one_of_its_files_changes(bundle_dir):
    _bundle(bundle_dir)
    _run(bundle_dir)

    assert _run(bundle_dir)[f"{ROOT}/desk"][1] is True
    (bundle_dir / "envs/desk/driver.py").write_text(DRIVER.format(supports=LINUX, buttons=("left",)))
    rewritten = _run(bundle_dir)

    assert rewritten[f"{ROOT}/desk"] == (2, False, ("files changed: driver.py",))
    assert Env.get(f"{ROOT}/desk").declaration.platforms[0].features["buttons"] == ["left"]


@pytest.mark.parametrize("toml, supports, buttons, problem", [
    ('type = "computer_driver"\n', LINUX, ("left",), "module is required"),
    ('type = "computer_driver"\nmodule = "server.py:Desk"\n', LINUX, ("left",),
     "module 'server.py:Desk' names no \"<file>:<class>\" in this folder; it has driver.py"),
    ('type = "computer_driver"\nmodule = "driver.py:Missing"\n', LINUX, ("left",),
     "driver.py has no ComputerDriverEnvironment or ComputerAppEnvironment subclass named Missing"),
    (TOML, LINUX, ("thumb",), "buttons include left"),
    (TOML, [], ("left",), "Desk declares no platform: name them with @computer_driver(supports=[...])"),
    ('type = "computer_driver"\nmodule = "driver.py:Desk"\nimage = "x"\n', LINUX, ("left",), "unknown key 'image'"),
    (f"{TOML}port = 0\n", LINUX, ("left",), "port must be 1 to 65535, not 0"),
    (f'{TOML}[install.freebsd]\n{SERVE}\n', LINUX, ("left",),
     "install.freebsd: an install is for an OS type agent-env composes: linux, macos, windows"),
    (f'{TOML}[install.linux]\npython = "requirements.txt"\n{SERVE}\n', LINUX, ("left",),
     "install.linux.python: 'requirements.txt' isn't in this folder"),
    (f'{TOML}[install.linux]\nfiles = "linux"\n{SERVE}\n', LINUX, ("left",),
     "install.linux.files: this folder has no 'linux' folder"),
    (f'{TOML}[install.linux]\nfiles = "../elsewhere"\n{SERVE}\n', LINUX, ("left",),
     "install.linux.files: Value error, '../elsewhere' must be a path inside the layer's folder"),
    (f'{TOML}[install.linux]\nservices = []\n', LINUX, ("left",), "install.linux.services: List should have at least 1"),
    (f'{TOML}[install.linux]\nservices = [{{ name = "d", command = "x" }}, {{ name = "d", command = "y" }}]\n', LINUX,
     ("left",), "install.linux.services: Value error, names a service twice: ['d', 'd']"),
    (f'{TOML}[install.linux]\nservices = [{{ name = "d", command = "x", scope = "root" }}]\n', LINUX, ("left",),
     "install.linux.services.0.scope: Input should be 'session' or 'system'"),
    (f'{TOML}[install.linux]\nrun = [{{ script = "setup.sh" }}]\n{SERVE}\n', LINUX, ("left",),
     "install.linux.run: 'setup.sh' isn't in this folder"),
    (f'{TOML}[install.linux]\npackages = {{ apt = ["two words"] }}\n{SERVE}\n', LINUX, ("left",),
     "each package is one word, as apt takes it, not ['two words']"),
    (f'{TOML}[install.linux]\nsources = [{{ apt = "https://ppa.example", suite = "noble", key = "k.asc" }}]\n{SERVE}\n',
     LINUX, ("left",), "sources are apt repositories to resolve packages from, and packages names none"),
    (f'{TOML}[install.linux]\ndownloads = [{{ url = "https://example.com/t", sha256 = "abc", to = "t" }}]\n{SERVE}\n',
     LINUX, ("left",), "install.linux.downloads.0.sha256: String should match pattern"),
    (f'{TOML}[install.linux]\nports = [70000]\n{SERVE}\n', LINUX, ("left",), "a port is 1 to 65535, not [70000]"),
    (f'{TOML}[install."linux/Omarchy"]\n{SERVE}\n', LINUX, ("left",),
     "install.linux/Omarchy: an install is for an OS type agent-env composes: linux, macos, windows, android, or one of its "
     "distributions as <os>/<distribution>"),
    (f'{TOML}[install."linux/omarchy"]\n{SERVE}\n', LINUX, ("left",),
     "install.linux/omarchy: no supports entry names 'omarchy' on linux, so this never applies"),
    (f'{TOML}[[known_failures."linux/omarchy"]]\ncheck = "P6"\nname = "typed text"\nreason = "its plugin"\n', LINUX,
     ("left",), "known_failures.linux/omarchy: no supports entry names 'omarchy' on linux, so this never applies"),
    (f'{TOML}placement = "provider"\n', LINUX, ("left",),
     "placement provider, a driver its device's provider serves, isn't supported yet: use inside or beside"),
    (f'{TOML}placement = "beside"\n', LINUX, ("left",),
     "placement is 'beside', but the driver's class says 'inside'"),
], ids=["no-module", "module-file", "module-class", "button", "no-platform", "unknown-key", "port", "install-os",
        "install-python", "install-files", "install-escape", "no-service", "service-twice", "service-scope",
        "run-missing", "apt-word", "sources-alone", "download-sha", "install-port", "distribution-key",
        "unsupported-distribution", "unsupported-known-failures", "placement-provider", "placement-disagrees"])
def test_a_driver_its_class_cant_be_read_from_is_refused_before_any_write(bundle_dir, toml, supports, buttons,
                                                                          problem):
    _bundle(bundle_dir, toml=toml, supports=supports, buttons=buttons)

    assert problem in _problems(bundle_dir)
    with pytest.raises(Exception):
        Env.get(f"{ROOT}/desk")


def _beside() -> str:
    return DRIVER.format(supports=ANDROID, buttons=("left",)).replace("    buttons = ",
                                                                      '    placement = "beside"\n    buttons = ')


ANDROID = [{"os": {"type": "android", "display": ["surfaceflinger"]}, "arch": ["amd64"]}]


def test_a_driver_beside_its_device_is_written_saying_so_and_its_card_echoes_it(bundle_dir):
    _bundle(bundle_dir, toml=f'{TOML}placement = "beside"\n', supports=ANDROID, **{"envs/desk/driver.py": _beside()})

    _run(bundle_dir)
    env = Env.get(f"{ROOT}/desk")

    assert env.placement == "beside" and env.declaration.platforms[0].features["placement"] == "beside"
    assert ComputerDriverEnv.from_dict(env.to_dict()).placement == "beside"


def test_a_driver_takes_an_install_and_known_failures_for_a_distribution_it_supports(bundle_dir):
    omarchy = [{"os": {"type": "linux", "display": ["x11"]}, "arch": ["amd64", "arm64"]},
               {"os": {"type": "linux", "distribution": "omarchy", "display": ["wayland"]}, "arch": ["amd64"]}]
    _bundle(bundle_dir, supports=omarchy, toml=(
        f'{TOML}[install.linux]\n{SERVE}\n\n[install."linux/omarchy"]\npython = "requirements.txt"\n{SERVE}\n\n'
        '[[known_failures."linux/omarchy"]]\ncheck = "P6"\nname = "typed text"\nreason = "its plugin"\n'),
        **{"envs/desk/requirements.txt": "mss>=9,<11\n"})

    _run(bundle_dir)

    desk = Env.get(f"{ROOT}/desk")
    assert set(desk.install) == {"linux", "linux/omarchy"} and desk.install["linux/omarchy"].python == "requirements.txt"
    assert [failure.name for failure in desk.known_failures["linux/omarchy"]] == ["typed text"]
    assert Env.get(desk.id, desk.version).install["linux/omarchy"].python == "requirements.txt"


@pytest.mark.parametrize("line", ["-r base.txt", "--requirement=base.txt", "-c pins.txt", "--constraint pins.txt",
                                  "-e .", "--editable ./desk", "./vendored", "../elsewhere/pkg", "/opt/pkg",
                                  "~/pkg", "file:///opt/pkg", "desk @ file:///opt/pkg", "-f wheels/",
                                  "--find-links=wheels"])
def test_a_requirements_file_naming_another_file_is_refused_before_any_write(bundle_dir, line):
    _bundle(bundle_dir, toml=f'{TOML}[install.linux]\npython = "requirements.txt"\n{SERVE}\n',
            **{"envs/desk/requirements.txt": f"mss>=9,<11\n{line}  # the lock wouldn't see it\n"})

    assert (f"install.linux.python: 'requirements.txt' line 2, {line + '  # the lock wouldn' + chr(39) + 't see it'!r}, "
            "names another file, which the lock of a requirements file doesn't cover") in _problems(bundle_dir)
    with pytest.raises(Exception):
        Env.get(f"{ROOT}/desk")


def test_a_dry_run_refuses_a_driver_folder_its_env_toml_doesnt_name_a_class_of(bundle_dir):
    _bundle(bundle_dir, toml='type = "computer_driver"\nmodule = "server.py:Desk"\n')

    with pytest.raises(BundleError) as caught:
        dry_run_bundle(bundle_dir)

    assert "module 'server.py:Desk' names no" in " ".join(caught.value.problems)


def test_a_driver_whose_class_takes_too_long_to_read_is_refused(bundle_dir, monkeypatch):
    monkeypatch.setattr(computer_driver, "DECLARE_TIMEOUT_S", 0.001)
    _bundle(bundle_dir)

    assert "reading driver.py:Desk took over 0.001 s" in _problems(bundle_dir)


@pytest.mark.asyncio
async def test_a_driver_env_deploys_only_inside_a_computer_env(bundle_dir):
    _bundle(bundle_dir)
    _run(bundle_dir)

    with pytest.raises(NotImplementedError, match="deploys inside a computer, never on its own"):
        await Env.get(f"{ROOT}/desk").deploy()


def test_a_run_naming_the_reference_driver_writes_the_shipped_one(tmp_path, monkeypatch, local_stores, cli_routing):
    monkeypatch.setenv("HOME", str(tmp_path))
    layout(tmp_path / "uses", {"tasks/t.json": json.dumps([
        {"id": "agent", "type": "deploy_agent", "env_ids": ["reference"]}])})
    plan = plan_bundle(resolve_bundle(parse_bundle(tmp_path / "uses")), installed=installed_bundles)

    written = {done.write.id for done in materialize(plan).writes}
    env = Env.get("@local/agentenv-framework/drivers/reference")

    assert "@local/agentenv-framework/drivers/reference" in written
    assert env.declaration.name == "reference" and len(env.declaration.platforms) == 2
    assert {"urn:agentenv:computer-pointer/v1", "urn:agentenv:computer-keyboard/v1",
            "urn:agentenv:computer-exec/v1"} <= set(env.declaration.platforms[0].provides)
    assert (env.port, env.install["linux"].python) == (18765, "requirements.txt")
    assert env.install["linux"].services[0].command.endswith("agentenv_protocol.computer.serve driver.py:ReferenceDriver")


def test_the_hcu_alias_registers_linux_and_windows_contracts_and_installations(tmp_path, monkeypatch, local_stores,
                                                                            cli_routing):
    monkeypatch.setenv("HOME", str(tmp_path))
    layout(tmp_path / "uses", {"tasks/t.json": json.dumps([
        {"id": "agent", "type": "deploy_agent", "env_ids": ["hcu"]}])})
    plan = plan_bundle(resolve_bundle(parse_bundle(tmp_path / "uses")), installed=installed_bundles)

    written = {done.write.id for done in materialize(plan).writes}
    env = Env.get("@local/agentenv-framework/drivers/hcu")

    assert env.id in written and env.declaration.name == "hcu"
    platforms = {declared.platform.os: declared for declared in env.declaration.platforms}
    assert {name: (declared.platform.arch, declared.platform.display) for name, declared in platforms.items()} == {
        "linux": ("amd64", "x11"), "windows": ("amd64", "dwm")}
    assert set(env.install) == {"linux", "windows"}
    for name, declared in platforms.items():
        assert {"urn:agentenv:computer-pointer/v1", "urn:agentenv:computer-keyboard/v1",
                "urn:agentenv:computer-exec/v1"} <= set(declared.provides)
        assert {"AX", "GUI"} <= set(declared.tools)
        install = env.install[name]
        assert install.python == ("requirements-windows.txt" if name == "windows" else "requirements.txt")
        assert install.run[0].script == ("install-windows.ps1" if name == "windows" else "install.sh")
        assert all(download.arch == "amd64" for download in install.downloads or [])
    assert {"mcp.json", "mcp-windows.json", "install-windows.ps1", "requirements-windows.txt"} <= set(
        env.files.file_artifact_ids)
    assert ComputerDriverEnv.from_dict(env.to_dict()).to_dict() == env.to_dict()
