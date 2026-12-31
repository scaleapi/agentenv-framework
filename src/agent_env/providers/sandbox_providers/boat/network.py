"""How an AgentEnv network policy becomes a boat network policy, and how a sandbox's policy reads back.

boat enforces a policy on the sandbox's host, outside the VM, so one policy covers ``dockerd`` and every container. An
allowlist is boat's ``allow`` mode: domains, ``*.`` wildcards, and public addresses or ranges. A domain entry allows
TCP 443 by TLS SNI and TCP 80 by HTTP Host; an address entry allows every protocol and port. An allowlist of nothing is
boat's ``deny`` mode. Commands, files and hosted ports reach a sandbox in every mode.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any

from boat_sdk.models import NetworkPolicyRequest

from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy

# boat keeps at most this many entries in an allowlist.
MAX_ENTRIES = 100
# Answers that refuse a create for its policy: a bad entry, no host that can enforce one now, and an API key without
# the ``network.write`` action.
REFUSALS = frozenset({"invalid_network_policy", "network_policy_unsupported", "api_key_action_forbidden"})
_NAME = re.compile(r"[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+\.?")


def entries(policy: NetworkPolicy) -> list[str]:
    """The allowlist of ``policy``: its hosts, then its addresses and ranges."""
    return list(dict.fromkeys([*policy.allow_hosts, *policy.allow_cidrs]))


def _range(entry: str) -> ipaddress.IPv4Network | ipaddress.IPv6Network | None:
    try:
        return ipaddress.ip_network(entry, strict=False)
    except ValueError:
        return None


def _allowed_entry(entry: str) -> bool:
    """A domain, a ``*.`` wildcard, or a public address or range, each bare, as boat's allowlist takes them."""
    if (network := _range(entry)) is not None:
        return network.is_global
    return _NAME.fullmatch(entry.removeprefix("*.")) is not None


def policy_problem(policy: NetworkPolicy) -> str | None:
    """Why boat cannot enforce ``policy``, or None when it can. boat itself refuses what this lets through, such as a
    wildcard on a public suffix or an entry that covers the boat API."""
    if not policy.restricts_egress:
        return None
    allowlist = entries(policy)
    if len(allowlist) > MAX_ENTRIES:
        return f"its allowlist has {len(allowlist)} entries, and boat keeps at most {MAX_ENTRIES}"
    if bad := [entry for entry in allowlist if not _allowed_entry(entry)]:
        return f"boat allowlists take domains, wildcards and public addresses or ranges, not {bad}"
    return None


def policy_request(policy: NetworkPolicy) -> NetworkPolicyRequest | None:
    """The ``network`` of a create for ``policy``. An unrestricted policy sends none, so the sandbox keeps the policy
    boat gives it by default, which a key without ``network.write`` may create."""
    if not policy.restricts_egress:
        return None
    allowlist = entries(policy)
    return NetworkPolicyRequest(mode="allow", allow=allowlist) if allowlist else NetworkPolicyRequest(mode="deny")


def policy_from_sandbox(network: Any) -> NetworkPolicy:
    """The policy boat reports for a sandbox; a sandbox with none is unrestricted."""
    if network is None or network.mode == "open":
        return NetworkPolicy()
    allowlist = list(network.allow or []) if network.mode == "allow" else []
    return NetworkPolicy(
        mode=NetworkMode.ALLOWLIST,
        allow_hosts=tuple(entry for entry in allowlist if _range(entry) is None),
        allow_cidrs=tuple(entry for entry in allowlist if _range(entry) is not None),
    )


def enforced(network: Any) -> bool:
    """Whether the sandbox's host enforces its policy. ``pending`` for a ``transfer`` counts: the host enforces the
    policy, and only boat's storage stays reachable until a restore ends."""
    return network is None or network.status != "pending" or network.pending_reason == "transfer"


def allows_host(policy: NetworkPolicy, host: str) -> bool:
    """Whether ``policy`` lets the sandbox reach ``host`` by boat's rules: an exact name, a ``*.domain`` entry, which
    covers ``domain`` and every name under it, or an address in a listed address or range."""
    if not policy.restricts_egress:
        return True
    host = host.lower().rstrip(".")
    if (address := _range(host)) is not None:
        return any(address.subnet_of(listed) for entry in entries(policy)
                   if (listed := _range(entry)) is not None and listed.version == address.version)
    for entry in policy.allow_hosts:
        entry = entry.lower().rstrip(".")
        if entry == host or (entry.startswith("*.") and (host == entry[2:] or host.endswith(entry[1:]))):
            return True
    return False
