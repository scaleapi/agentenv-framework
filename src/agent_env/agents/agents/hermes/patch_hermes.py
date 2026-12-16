"""The image's one edit to the Hermes it installs, made at build: Hermes' check for a cloud platform that serves Claude
under Anthropic's own thinking signatures (Bedrock, Vertex AI, Azure AI Foundry) also takes the model proxy whose host
the bridge names in ``CLAUDE_PROXY_HOST_ENV``. The proxy relays Claude's signed thinking unchanged, as those platforms
do; on any other host Hermes' Anthropic transport strips the thinking from earlier calls as an unknown relay's
(``agent/anthropic_thinking_policy.py``). The bridge names the proxy only for a turn of Hermes tuned on that transport
(``native_transports``), so without the variable the check is Hermes' own.

Each edit replaces text that must occur exactly once in the file at ``PATCH_HERMES_COMMIT``, which a test holds to the
Dockerfile's ``HERMES_COMMIT``: a Hermes release that changes it fails the build rather than a turn."""

from __future__ import annotations

import sys
from pathlib import Path

# The Hermes release whose text the edits below replace.
PATCH_HERMES_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"
# The model proxy's host, in the environment of a Hermes turn that sends Claude through Anthropic's Messages API.
CLAUDE_PROXY_HOST_ENV = "AGENTENV_HERMES_CLAUDE_PROXY_HOST"

_PLATFORM_CHECK = '''def _is_claude_platform_endpoint(base_url: str | None) -> bool:
    """Cloud platforms serving Claude under Anthropic's own thinking signatures: Bedrock, Vertex AI and
    Azure AI Foundry ``/anthropic``. Anthropic documents ``signature`` values as compatible across the
    Claude API, Bedrock and Google Cloud, so these replay signed thinking like the direct API."""
    return (
        _is_bedrock_runtime_endpoint(base_url)
        or _is_vertex_ai_endpoint(base_url)
        or _is_azure_anthropic_endpoint(base_url)
    )
'''
_PLATFORM_CHECK_WITH_PROXY = _PLATFORM_CHECK.replace(
    "        or _is_azure_anthropic_endpoint(base_url)\n    )\n",
    "        or _is_azure_anthropic_endpoint(base_url)\n        or _is_agentenv_claude_proxy(base_url)\n    )\n",
) + f'''

def _is_agentenv_claude_proxy(base_url: str | None) -> bool:
    """agent-env: the model proxy whose host the agent's bridge names in {CLAUDE_PROXY_HOST_ENV}, which relays
    Claude's signed thinking unchanged; no host without it."""
    import os

    host = os.environ.get("{CLAUDE_PROXY_HOST_ENV}", "").strip().lower()
    return bool(host) and base_url_hostname(base_url or "") == host
'''

# Each file the image edits, relative to Hermes' checkout, and the (text, replacement) pairs it gets.
EDITS: dict[str, tuple[tuple[str, str], ...]] = {
    "agent/anthropic_endpoints.py": ((_PLATFORM_CHECK, _PLATFORM_CHECK_WITH_PROXY),),
}


def edited(text: str, edits: tuple[tuple[str, str], ...], name: str) -> str:
    """``text`` with each edit made; raises when an edit's text doesn't occur exactly once."""
    for old, new in edits:
        if (count := text.count(old)) != 1:
            raise ValueError(f"{name} holds the text an edit replaces {count} times, not once: Hermes changed it since "
                             f"{PATCH_HERMES_COMMIT}, so read the edit again against the new release")
        text = text.replace(old, new)
    return text


def main(root: str) -> None:
    for name, edits in EDITS.items():
        path = Path(root) / name
        path.write_text(edited(path.read_text(), edits, name))


if __name__ == "__main__":
    main(sys.argv[1])
