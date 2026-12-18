"""Role tokens: what a caller presents, in ``AgentEnv-Role-Token``, to be served as a named role by a gateway that
requires them. A role's token is derived from the env's control token, so the gateway and the env's deployer each
compute it and neither stores it."""

from __future__ import annotations

import hashlib
import hmac


def role_token(control_token: str, role: str) -> str:
    """``role``'s token on the env whose control token is ``control_token``: the same for every call, and different
    for each role and each env."""
    return hmac.new(control_token.encode(), f"agentenv-role:{role}".encode(), hashlib.sha256).hexdigest()


def is_role_token(control_token: str, role: str, presented: bytes) -> bool:
    """Whether ``presented``, a header's value, is ``role``'s token on the env whose control token is
    ``control_token``."""
    return hmac.compare_digest(role_token(control_token, role).encode(), presented.strip())
