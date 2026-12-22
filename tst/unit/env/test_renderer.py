"""Renderer references survive storage without changing documents that omit them."""

import json

import pytest

from agent_env.artifact import DockerImageArtifact, EnvironmentArtifact, EnvironmentUniverseArtifact, FileArtifact
from agent_env.artifact.ref import ArtifactRef
from agent_env.artifact.store import get_artifact_store
from agent_env.bundle import BundleError, parse_bundle
from agent_env.bundle.authoring import AuthoringContext
from agent_env.entity.export import FolderExport
from agent_env.env.env import Env
from agent_env.env.envs.gateway_server import GatewayEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.envs.service_db import ServiceDBEnv
from agent_env.env.envs.website import WebsiteEnv
from tst.unit.env.envs._computer import _app, _base, _driver, _put


@pytest.fixture
def image(local_stores):
    return get_artifact_store().put_document(DockerImageArtifact(
        id="image", image_name="registry.example/test:v1", description=""))


@pytest.mark.parametrize("renderer", [None, "viewer:2", "pages/index.html"])
def test_renderer_round_trip(image, renderer):
    server = MCPServerEnv.put(id="server", environment_name="mail", docker_image_artifact=image, renderer=renderer)
    site = WebsiteEnv.put(id="site", environment_name="calendar", server_docker_image_artifact=image, renderer=renderer)
    group = MultiEnv.put(id="group", mcp_server_envs=[server], website_envs=[site], renderer=renderer)
    gateway = GatewayEnv.put(id="gateway", docker_image_artifact=image, renderer=renderer)
    database = ServiceDBEnv.put(id="db", db_docker_image_artifact=image, db_web_docker_image_artifact=image,
                                db_mcp_docker_image_artifact=image, renderer=renderer)
    for env in (server, site, group, gateway, database):
        data = env.to_dict()
        assert ("renderer" in data) == (renderer is not None)
        assert data.get("renderer") == renderer
        assert type(env).from_dict(data).renderer == renderer
        assert Env.get(env.id).renderer == renderer
    assert Env.get(group.id).mcp_server_envs[0].renderer == renderer


def test_computer_renderers_are_independent(image, cli_routing, tmp_path):
    base = _base(image)
    template = _driver(tmp_path / "driver")
    driver = type(template).put(id=template.id, files=template.files, module=template.module, install=template.install,
                                declaration=template.declaration, renderer="driver.html")
    app = _app(None, None, tmp_path / "app", compose=False, renderer="app.html")
    env = _put(base, driver, apps=[app], compose=False, renderer="desktop.html")
    saved = Env.get(env.id)
    assert (saved.renderer, saved.driver.renderer, saved.apps[0].renderer) == ("desktop.html", "driver.html", "app.html")


def test_environment_pin_and_universe_description_are_optional(image):
    server = MCPServerEnv.put(id="server", environment_name="mail", docker_image_artifact=image)
    file = FileArtifact.put_bytes("inbox", filename="inbox.json", content=b"[]", description="Mail")
    artifact = EnvironmentArtifact.put("state", environment_name="mail", file_artifact=file)
    universe = EnvironmentUniverseArtifact.put("world", environment_artifacts=[artifact])
    assert "environment_ref" not in json.loads(artifact.model_dump_json(by_alias=True))
    assert "description" not in json.loads(universe.model_dump_json(by_alias=True))

    pin = {"id": "server", "version": 1}
    for ref in (server, pin, ArtifactRef(**pin)):
        artifact = EnvironmentArtifact.put("state", environment_name="mail", file_artifact=file, environment_ref=ref)
        assert EnvironmentArtifact.get("state").model_dump(by_alias=True)["environment_ref"] == pin
    with pytest.raises(ValueError):
        EnvironmentArtifact.put("state", environment_name="mail", file_artifact=file, environment_ref={"id": "server"})

    EnvironmentUniverseArtifact.put("world", environment_artifacts=[artifact], description="An empty inbox")
    saved = EnvironmentUniverseArtifact.get("world")
    assert saved.model_dump()["description"] == "An empty inbox"
    assert saved.get_environment_artifacts()[0].environment_ref == ArtifactRef(**pin)


class _Export(FolderExport):
    def ref(self, entity):
        return entity.id

    def image(self, artifact, key="image"):
        return artifact.id


def test_renderer_and_environment_pin_in_authored_toml(image, cli_routing, tmp_path):
    root = tmp_path / "kit"
    for name, config in {
        "envs/mail/env.toml": 'environment_name = "mail"\nimage = "image"\nrenderer = "reader:2"',
        "envs/site/env.toml": 'type = "website"\nenvironment_name = "site"\nbackend_image = "image"\n'
                              'renderer = "site.html"',
        "envs/team/env.toml": 'type = "multi"\nmcp_server_envs = ["@local/~/kit/mail"]\nrenderer = "team"',
        "artifacts/state/artifact.toml": 'type = "environment"\nenvironment_name = "mail"\n'
                                         'environment_ref = { id = "@local/~/kit/mail", version = 1 }',
        "artifacts/state/data.json": "[]",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config)
    bundle = parse_bundle(root, id_root="@local/~/kit")
    entries = {entry.name: entry for entry in bundle.entries}
    for name, cls in (("mail", MCPServerEnv), ("site", WebsiteEnv), ("team", MultiEnv), ("state", EnvironmentArtifact)):
        entry = entries[name]
        entity = cls.from_toml(entry.config, AuthoringContext(bundle, entry))
        written = entity.to_toml(_Export(tmp_path / "export"))
        key = "environment_ref" if cls is EnvironmentArtifact else "renderer"
        assert written[key] == entry.config[key]

    ctx = AuthoringContext(bundle, entries["state"])
    with pytest.raises(BundleError, match="environment_ref"):
        EnvironmentArtifact.accept_toml({"environment_name": "mail", "environment_ref": {"version": 1}}, ctx)


def test_exporting_a_universe_keeps_the_environment_pin(image, cli_routing, tmp_path):
    server = MCPServerEnv.put(id="server", environment_name="mail", docker_image_artifact=image)
    file = FileArtifact.put_bytes("inbox", filename="inbox.json", content=b"[]", description="Mail")
    state = EnvironmentArtifact.put("state", environment_name="mail", file_artifact=file, environment_ref=server)
    world = EnvironmentUniverseArtifact.put("world", environment_artifacts=[state], description="An empty inbox")
    folder = tmp_path / "kit/artifacts/inbox"
    folder.mkdir(parents=True)
    (folder / "artifact.toml").write_text('type = "environment_universe"')
    written = world.to_toml(_Export(folder))
    bundle = parse_bundle(tmp_path / "kit", id_root="@local/~/kit")
    restored = EnvironmentUniverseArtifact.from_toml(written, AuthoringContext(bundle, bundle.entries[0]))
    assert restored.description == "An empty inbox"
    assert restored.get_environment_artifacts()[0].environment_ref == ArtifactRef(id="server", version=1)
