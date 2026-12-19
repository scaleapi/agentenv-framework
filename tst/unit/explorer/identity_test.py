"""Who calls the explorer: the identity resolver ``[explorer.identity]`` names, a local person by default, and the
``/api/v1/me`` route that answers with it, or 401 when the resolver finds no one."""

from typing import Optional

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from agent_env.config import configure, reset_config, set_document_store
from agent_env.config.describe import describe_config
from agent_env.config.errors import ConfigError
from agent_env.explorer.identity import Identity, IdentityKind, IdentityResolver, LocalIdentityResolver, \
    load_identity_resolver
from agent_env.store.document_store.sqlite_document_store import LocalSqliteDocumentStore


class HeaderIdentity(IdentityResolver):
    """A resolver that reads the caller from headers it owns, as a deployment's token check would: ``X-Test-Id``,
    ``X-Test-Groups`` (comma-separated) and ``X-Test-Kind``; no ``X-Test-Id``, no identity."""

    def __init__(self, tenant: str = "acme") -> None:
        self.tenant = tenant

    async def resolve(self, request) -> Optional[Identity]:
        identity_id = request.headers.get("x-test-id")
        if not identity_id:
            return None
        groups = tuple(g for g in (request.headers.get("x-test-groups") or "").split(",") if g)
        return Identity(id=identity_id, tenant=self.tenant, groups=groups,
                        kind=IdentityKind(request.headers.get("x-test-kind") or "person"))


class NotAResolver:
    pass


def _config(tmp_path, monkeypatch, body: str = "") -> None:
    path = tmp_path / "config.toml"
    path.write_text(body)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(path))
    reset_config()
    configure()
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "documents.db")))


@pytest.fixture
def app_with(tmp_path, monkeypatch):
    """A client of an explorer built under the config ``body``."""
    from agent_env.explorer.app import create_app

    clients = []

    def build(body: str = "") -> TestClient:
        _config(tmp_path, monkeypatch, body)
        client = TestClient(create_app(), base_url="http://localhost")
        clients.append(client)
        return client

    yield build
    reset_config()


def test_the_default_resolver_answers_one_local_person(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)

    resolver = load_identity_resolver()

    assert isinstance(resolver, LocalIdentityResolver)
    assert resolver.identity == Identity(id="local", tenant="local", groups=(), kind=IdentityKind.PERSON)


def test_the_local_person_is_configured_without_naming_an_impl(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[explorer.identity.config]\nid = "ann"\ntenant = "home"\ngroups = ["ops"]\n')

    assert load_identity_resolver().identity == Identity(id="ann", tenant="home", groups=("ops",),
                                                         kind=IdentityKind.PERSON)


def test_config_names_the_resolver_and_hands_it_its_table(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[explorer.identity]\nimpl = "tst.unit.explorer.identity_test:HeaderIdentity"\n'
                                   '[explorer.identity.config]\ntenant = "globex"\n')

    resolver = load_identity_resolver()

    assert isinstance(resolver, HeaderIdentity) and resolver.tenant == "globex"


def test_a_class_that_is_not_a_resolver_is_refused_when_the_app_is_built(app_with):
    with pytest.raises(ConfigError):
        app_with('[explorer.identity]\nimpl = "tst.unit.explorer.identity_test:NotAResolver"\n')


def test_a_key_the_resolver_does_not_take_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[explorer.identity.config]\nrole = "admin"\n')

    with pytest.raises(ConfigError, match="role"):
        load_identity_resolver()


def test_the_config_report_reads_the_identity_table_without_a_warning(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[explorer.identity]\nimpl = "tst.unit.explorer.identity_test:HeaderIdentity"\n'
                                   '[explorer.identity.config]\ntenant = "globex"\n')

    assert not [w for w in describe_config().warnings if "identity" in w]


def test_me_answers_the_resolvers_identity(app_with):
    client = app_with()

    assert client.get("/api/v1/me").json() == {"id": "local", "tenant": "local", "groups": [], "kind": "person"}


def test_me_reads_the_caller_from_the_configured_resolver_alone(app_with):
    client = app_with('[explorer.identity]\nimpl = "tst.unit.explorer.identity_test:HeaderIdentity"\n')

    assert client.get("/api/v1/me", headers={"x-test-id": "ann", "x-test-groups": "ops,qa",
                                             "x-test-kind": "service"}).json() == {
        "id": "ann", "tenant": "acme", "groups": ["ops", "qa"], "kind": "service"}
    assert client.get("/api/v1/me").status_code == 401
    assert client.get("/api/v1/me", headers={"authorization": "Bearer ann", "x-identity": "ann"}).status_code == 401
