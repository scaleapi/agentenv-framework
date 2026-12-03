"""deploy_agent's ``egress_proxy``: an allowlisted agent reaches the web only through an explicit proxy another sandbox
of the run serves, with its exact host allowlisted and, optionally, its public CA trusted; nothing is stored."""

from __future__ import annotations

import hashlib
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

from agent_env.providers.sandbox_providers.local_docker.provider import LOCAL_TRUST_DIR
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM
from agent_env.task_step.context import StepContextError, TaskStepContext

PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
DIRECT_HOSTS = ("localhost", "127.0.0.1", "::1")
TRUST_FILES = (f"{LOCAL_TRUST_DIR}/ca.pem", f"{LOCAL_TRUST_DIR}/ca-bundle.pem")
CA_MAX_BYTES = 16 << 10
MAX_PORT = 65535
ERROR_TAIL = 300  # the most of a command's stderr an error repeats
_PEM_CERT = b"-----BEGIN CERTIFICATE-----"


@dataclass(frozen=True)
class EgressProxy:
    sandbox_name: str
    port: int
    container_name: Optional[str] = None
    ca_cert_path: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> EgressProxy:
        if not isinstance(data, dict):
            raise ValueError(f"egress_proxy must be a mapping, got {type(data).__name__}")
        unknown = set(data) - {"sandbox_name", "port", "container_name", "ca_cert_path"}
        if unknown:
            raise ValueError(f"egress_proxy takes no {sorted(unknown)}")
        name, port = data.get("sandbox_name"), data.get("port")
        if not isinstance(name, str) or not name:
            raise ValueError("egress_proxy needs the sandbox_name of a deploy_sandbox step")
        if isinstance(port, bool) or not isinstance(port, int) or not 0 < port <= MAX_PORT:
            raise ValueError(f"egress_proxy port must be a port number, not {port!r}")
        container, path = data.get("container_name"), data.get("ca_cert_path")
        if container is not None and (not isinstance(container, str) or not container):
            raise ValueError(f"egress_proxy container_name must be a name, not {container!r}")
        if path is not None and (not isinstance(path, str) or not path.startswith("/")):
            raise ValueError(f"egress_proxy ca_cert_path must be an absolute path, not {path!r}")
        return cls(sandbox_name=name, port=port, container_name=container, ca_cert_path=path)

    def to_dict(self) -> dict:
        return {"sandbox_name": self.sandbox_name, "port": self.port, "container_name": self.container_name,
                "ca_cert_path": self.ca_cert_path}


def proxy_url(context: TaskStepContext, spec: EgressProxy) -> str:
    """The URL the run's tunnel serves the proxy's port at."""
    ds = next((s for s in context.deployed_sandboxes if s.sandbox_name == spec.sandbox_name), None)
    if ds is None:
        raise StepContextError(f"egress_proxy sandbox '{spec.sandbox_name}' is not deployed; deploy it with "
                               "deploy_sandbox before this step")
    url = (ds.tunnel_urls or {}).get(str(spec.port))
    if not url or not urlsplit(url).hostname:
        raise StepContextError(f"egress_proxy sandbox '{spec.sandbox_name}' exposes no port {spec.port}; deploy it "
                               f"with exposed_ports=[{spec.port}]")
    return url


def restricted_to(policy: Optional[NetworkPolicy], url: str) -> NetworkPolicy:
    """``policy`` with the proxy's exact host added; only an allowlist, or the agent could go around the proxy."""
    if policy is None or not policy.restricts_egress:
        raise ValueError("egress_proxy needs an allowlist network_policy: without one the agent can bypass the proxy")
    return policy.with_hosts([urlsplit(url).hostname])


def direct_hosts(policy: NetworkPolicy, urls: list[str], proxy: str) -> list[str]:
    """The hosts the agent reaches without the proxy: those its allowlist already admits (``*.x`` as ``.x``, as
    NO_PROXY spells a suffix) and those of ``urls``, its model endpoint and envs among them; never the proxy's own."""
    named = [h[1:] if h.startswith("*.") else h for h in policy.allow_hosts]
    own = urlsplit(proxy).hostname
    return [h for h in dict.fromkeys([*named, *(urlsplit(u).hostname for u in urls)]) if h and h != own]


def proxy_env(url: str, direct: list[str], env_vars: Mapping[str, str]) -> dict[str, str]:
    """Proxy variables for the agent, ``direct`` and the step's own NO_PROXY hosts excepted; refuses a step's proxy."""
    if set_by_step := sorted(n for b in PROXY_VARS for n in (b, b.lower()) if n in env_vars):
        raise ValueError(f"egress_proxy sets the agent's proxy; the step's env_vars must not set {set_by_step}")
    own = [h.strip() for n in ("NO_PROXY", "no_proxy") for h in (env_vars.get(n) or "").split(",")]
    hosts = ",".join(dict.fromkeys(filter(None, [*DIRECT_HOSTS, *direct, *own])))
    return {**{name: url for base in PROXY_VARS for name in (base, base.lower())},
            "NO_PROXY": hosts, "no_proxy": hosts, "NODE_USE_ENV_PROXY": "1"}


def checked_ca(pem: bytes) -> tuple[bytes, str]:
    """``pem`` as one CA certificate and its SHA-256; anything else, a private key above all, is refused."""
    if len(pem) > CA_MAX_BYTES or b"PRIVATE KEY" in pem or pem.count(_PEM_CERT) != 1:
        raise ValueError("egress_proxy ca_cert_path must hold exactly one PEM certificate and no key")
    cert = x509.load_pem_x509_certificate(pem)
    try:
        is_ca = cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    except x509.ExtensionNotFound:
        is_ca = False
    if not is_ca:
        raise ValueError("egress_proxy ca_cert_path holds a certificate that is not a CA")
    der = cert.public_bytes(Encoding.DER)
    return cert.public_bytes(Encoding.PEM), hashlib.sha256(der).hexdigest()


async def read_ca(context: TaskStepContext, spec: EgressProxy) -> tuple[bytes, str]:
    """The proxy's CA certificate, read from its sandbox (or its container there), and its fingerprint."""
    from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider, get_sandbox_provider

    ds = next(s for s in context.deployed_sandboxes if s.sandbox_name == spec.sandbox_name)
    provider = build_sandbox_provider(ds.sandbox_type) if ds.sandbox_type else get_sandbox_provider()
    sandbox = await provider.get_sandbox(ds.sandbox_id)
    if spec.container_name:
        container = sandbox.scoped_name(spec.container_name)
        args = ("sudo", "docker", "exec", container, "cat", spec.ca_cert_path)
    else:
        args = ("sudo", "cat", spec.ca_cert_path) if ds.sandbox_mode == SANDBOX_MODE_VM else ("cat", spec.ca_cert_path)
    code, out, err = await sandbox.exec_with_output(*args)
    if code != 0:
        raise RuntimeError(f"egress_proxy could not read {spec.ca_cert_path} in '{spec.sandbox_name}': {err[-ERROR_TAIL:]}")
    return checked_ca(out.encode())


async def trust_ca(sandbox, container: Optional[str], pem: bytes) -> None:
    """Append ``pem`` to the agent's trust files, as root; an agent image without them is refused."""
    files = " ".join(shlex.quote(f) for f in TRUST_FILES)
    script = (f"for f in {files}; do test -f \"$f\" || {{ echo \"no $f\" >&2; exit 3; }}; done; "
              f"for f in {files}; do printf '%s\\n' {shlex.quote(pem.decode().strip())} >> \"$f\"; done")
    if container is not None:
        args = ("sudo", "docker", "exec", "-u", "0", container, "sh", "-c", script)
    elif sandbox.mode == SANDBOX_MODE_VM:
        args = ("sudo", "sh", "-c", script)
    else:
        args = ("sh", "-c", script)
    code, _, err = await sandbox.exec_with_output(*args)
    if code != 0:
        raise RuntimeError(f"egress_proxy could not add the proxy's CA to the agent's trust files: {err[-ERROR_TAIL:]}")
