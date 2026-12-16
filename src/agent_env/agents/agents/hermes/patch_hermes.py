"""The image's edits to the Hermes it installs, made at build, each for a turn of Hermes tuned and inert without the
variable the bridge sets for that turn (``native_transports``), so Hermes as shipped runs Hermes' own code:

- Claude. Hermes' check for a cloud platform that serves Claude under Anthropic's own thinking signatures (Bedrock,
  Vertex AI, Azure AI Foundry) also takes the model proxy whose host the bridge names in ``CLAUDE_PROXY_HOST_ENV``. The
  proxy relays Claude's signed thinking unchanged, as those platforms do; on any other host Hermes' Anthropic transport
  strips the thinking from earlier calls as an unknown relay's (``agent/anthropic_thinking_policy.py``). On a turn
  sent to the proxy's Anthropic passthrough, which the bridge marks with ``CLAUDE_BINDING_ENV`` as it adds the beta
  header ``CLAUDE_BINDING_BETA``, each thinking block is also bound to the conversation before it
  (``thinking.block_binding``, prefix mismatch: drop the block), as the neutral harness sends Claude.
- Gemini. Hermes' native Gemini client (``agent/gemini_native_adapter.py``: generateContent, thought signatures kept on
  the parts they came on) serves only Google's own hosts, and only for its Gemini providers; it also serves the proxy's
  Gemini passthrough the bridge names in ``GEMINI_PROXY_BASE_ENV``, for the turn's calls and its auxiliary ones (its
  title, its compaction's summaries), which Hermes would send that endpoint as chat completions. There it sends the turn's effort, which the bridge picks for the model, as
  ``thinkingConfig.thinkingLevel`` with thoughts included (Hermes' custom provider sends ``reasoning_effort``, which the
  native client has no field for), and a request Gemini refuses for its replayed thought signatures goes again once
  with each model turn that carried one rebuilt as its text and calls, Google's placeholder signature on its first
  call, as the neutral harness resends it.

Each edit replaces text that must occur exactly once in the file at ``PATCH_HERMES_COMMIT``, which a test holds to the
Dockerfile's ``HERMES_COMMIT``: a Hermes release that changes it fails the build rather than a turn."""

from __future__ import annotations

import sys
from pathlib import Path

# The Hermes release whose text the edits below replace.
PATCH_HERMES_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"
# The model proxy's host, in the environment of a Hermes turn that sends Claude through Anthropic's Messages API.
CLAUDE_PROXY_HOST_ENV = "AGENTENV_HERMES_CLAUDE_PROXY_HOST"
# The proxy's Gemini passthrough (``<proxy>/gemini/v1beta``), in the environment of a Hermes tuned Gemini turn.
GEMINI_PROXY_BASE_ENV = "AGENTENV_HERMES_GEMINI_PROXY_BASE"
# Set ("1") for a Hermes tuned Claude turn on the proxy's Anthropic passthrough, the one route the bridge sends the beta
# on: thinking.block_binding goes only where its beta goes.
CLAUDE_BINDING_ENV = "AGENTENV_HERMES_CLAUDE_BLOCK_BINDING"
# Anthropic's thinking-binding control: the beta header a request with ``thinking.block_binding`` carries.
CLAUDE_BINDING_BETA = "thinking-binding-controls-2026-08-01"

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

_THINKING_KWARGS_DEF = ("def _thinking_kwargs(reasoning_config: dict[str, Any], model: str, effective_max_tokens: int) "
                        "-> dict[str, Any]:\n")
_BLOCK_BINDING = f'''def _agentenv_block_binding() -> dict[str, Any]:
    """agent-env: on a Hermes tuned Claude turn on the proxy's Anthropic passthrough (the bridge sets
    {CLAUDE_BINDING_ENV} as it sends the beta header, {CLAUDE_BINDING_BETA}) each thinking block is bound to the
    conversation before it, and dropped rather than refused when it goes back on a changed history; nothing otherwise,
    the binding being a beta field no other route gets the beta for."""
    import os

    if os.environ.get("{CLAUDE_BINDING_ENV}") == "1":
        return {{"block_binding": {{"prefix_mismatch_behavior": "drop_block"}}}}
    return {{}}


'''
_ADAPTIVE_RETURN = ('        return {"thinking": {"type": "adaptive", "display": "summarized"}, '
                    '"output_config": {"effort": adaptive_effort}}\n')
_ADAPTIVE_RETURN_BOUND = ('        return {"thinking": {"type": "adaptive", "display": "summarized", '
                          '**_agentenv_block_binding()},\n                "output_config": {"effort": adaptive_effort}}\n')

_NATIVE_CHECK_DEF = "def is_native_gemini_base_url(base_url: str) -> bool:\n"
_GEMINI_HELPERS = f'''def _is_agentenv_gemini_proxy(base_url: Any) -> bool:
    """agent-env: the proxy's Gemini passthrough, which the agent's bridge names in {GEMINI_PROXY_BASE_ENV} for a
    Hermes tuned Gemini turn and which speaks Gemini's native API; none without it."""
    import os

    def bare(url: Any) -> str:
        url = str(url or "").strip().rstrip("/").lower()
        return url[: -len("/v1beta")] if url.endswith("/v1beta") else url

    base = bare(os.environ.get("{GEMINI_PROXY_BASE_ENV}"))
    return bool(base) and bare(base_url) == base


def _agentenv_thinking_config(base_url: Any, model: str, effort: Any) -> Optional[dict[str, Any]]:
    """agent-env: on the proxy's passthrough, the turn's reasoning effort (the custom provider's ``reasoning_effort``,
    the level the bridge picked for the model) as ``thinkingLevel`` with thoughts included, as the neutral harness
    sends it; at none, Hermes' own setting for thinking off. None elsewhere, or with no effort."""
    if not effort or not _is_agentenv_gemini_proxy(base_url):
        return None
    level = str(effort).strip().lower()
    if level == "none":
        from agent.transports.chat_completions import _build_gemini_thinking_config

        return _build_gemini_thinking_config(bare_gemini_model_id(model), {{"effort": "none"}})
    return {{"thinkingLevel": level, "includeThoughts": True}}


def _agentenv_without_signatures(base_url: Any, status: int, error_text: Any,
                                 request: dict[str, Any]) -> Optional[dict[str, Any]]:
    """agent-env: on the proxy's passthrough, a request Gemini refused (400) for its replayed thought signatures (one
    Gemini backend can't read another's, and the router picks one per call), with each model turn that carried one
    rebuilt as its text and calls, Google's placeholder signature on its first call, as the neutral harness resends
    it. None for any other refusal, elsewhere, or for a request that carried no signature."""
    text = str(error_text or "").lower()
    if status != 400 or not ("thought signature" in text or "thought_signature" in text):
        return None
    if not _is_agentenv_gemini_proxy(base_url):
        return None
    contents, carried = [], False
    for content in request.get("contents") or []:
        parts = content.get("parts") if isinstance(content, dict) and content.get("role") == "model" else None
        if not isinstance(parts, list) or not any(
                isinstance(p, dict) and (p.get("thought") or p.get("thoughtSignature") not in (None, _SKIP_SIGNATURE))
                for p in parts):
            contents.append(content)
            continue
        carried, rebuilt, signed = True, [], False
        for part in parts:
            if not isinstance(part, dict) or part.get("thought"):
                continue
            part = {{key: value for key, value in part.items() if key != "thoughtSignature"}}
            if "functionCall" in part and not signed:
                part["thoughtSignature"], signed = _SKIP_SIGNATURE, True
            rebuilt.append(part)
        if rebuilt:
            contents.append({{**content, "parts": rebuilt}})
    return {{**request, "contents": contents}} if carried else None


'''
_NATIVE_CHECK_RETURN = ('    return "generativelanguage.googleapis.com" in normalized or '
                        'is_vertex_express_base_url(normalized)\n')
_NATIVE_CHECK_RETURN_PROXY = ('    return ("generativelanguage.googleapis.com" in normalized or '
                              'is_vertex_express_base_url(normalized)\n            or _is_agentenv_gemini_proxy(normalized))\n')
_THINKING_ARG = ('            top_p=top_p, stop=stop, thinking_config=extra.get("thinking_config") or '
                 'extra.get("thinkingConfig"),\n')
_THINKING_ARG_EFFORT = ('            top_p=top_p, stop=stop, thinking_config=extra.get("thinking_config") or '
                        'extra.get("thinkingConfig")\n'
                        '            or _agentenv_thinking_config(self.base_url, model, _.get("reasoning_effort")),\n')
_RESEND_LOG = ('"Gemini refused the replayed thought signatures; sending the request again once with its model turns '
               'rebuilt"')
_STREAM_OPEN = '''        resume, sends = None, 0
        while True:
            try:
                headers = {**self._headers(), "Accept": "text/event-stream"}
                with self._http.stream("POST", url, json=body, headers=headers, timeout=timeout) as response:
                    if response.status_code != 200:
                        raise self._http_error(response, read_streaming_error_body(response))
'''
_STREAM_OPEN_RESEND = f'''        resume, sends, resent = None, 0, False
        while True:
            try:
                headers = {{**self._headers(), "Accept": "text/event-stream"}}
                with self._http.stream("POST", url, json=body, headers=headers, timeout=timeout) as response:
                    if response.status_code != 200:
                        error_body = read_streaming_error_body(response)
                        rebuilt = None if resent else _agentenv_without_signatures(
                            self.base_url, response.status_code, error_body, body)
                        if rebuilt is None:
                            raise self._http_error(response, error_body)
                        logger.warning({_RESEND_LOG})
                        request = body = rebuilt
                        resent = True
                        continue
'''
_GENERATE = '''    def _generate(self, url: str, request: dict[str, Any], timeout: Any) -> dict[str, Any]:
        response = self._http.post(url, json=request, headers=self._headers(), timeout=timeout)
        if response.status_code != 200:
            raise self._http_error(response)
'''
_GENERATE_RESEND = f'''    def _generate(self, url: str, request: dict[str, Any], timeout: Any) -> dict[str, Any]:
        response = self._http.post(url, json=request, headers=self._headers(), timeout=timeout)
        if response.status_code != 200 and (rebuilt := _agentenv_without_signatures(
                self.base_url, response.status_code, response.text, request)) is not None:
            logger.warning({_RESEND_LOG})
            response = self._http.post(url, json=rebuilt, headers=self._headers(), timeout=timeout)
        if response.status_code != 200:
            raise self._http_error(response)
'''

_NATIVE_PROVIDER_GATE = ("    from agent.auxiliary_client import _GEMINI_NATIVE_PROVIDER_NAMES\n"
                         "    if agent.provider in _GEMINI_NATIVE_PROVIDER_NAMES:\n")
_NATIVE_PROVIDER_GATE_PROXY = ("    from agent.auxiliary_client import _GEMINI_NATIVE_PROVIDER_NAMES\n"
                               "    from agent.gemini_native_adapter import _is_agentenv_gemini_proxy\n"
                               "    if agent.provider in _GEMINI_NATIVE_PROVIDER_NAMES or "
                               "_is_agentenv_gemini_proxy(client_kwargs.get(\"base_url\")):\n")
_AUX_CLIENT = "    kwargs = {**_openai_http_client_kwargs(base_url), **kwargs}\n"
_AUX_CLIENT_PROXY = _AUX_CLIENT + '''    from agent.gemini_native_adapter import GeminiNativeClient, _is_agentenv_gemini_proxy

    if _is_agentenv_gemini_proxy(base_url):
        # agent-env: the proxy's Gemini passthrough speaks Gemini's native API (the agent's patch_hermes.py).
        return GeminiNativeClient(api_key=api_key, base_url=base_url, **kwargs)
'''

# Each file the image edits, relative to Hermes' checkout, and the (text, replacement) pairs it gets.
EDITS: dict[str, tuple[tuple[str, str], ...]] = {
    "agent/anthropic_endpoints.py": ((_PLATFORM_CHECK, _PLATFORM_CHECK_WITH_PROXY),),
    "agent/anthropic_adapter.py": ((_THINKING_KWARGS_DEF, _BLOCK_BINDING + _THINKING_KWARGS_DEF),
                                   (_ADAPTIVE_RETURN, _ADAPTIVE_RETURN_BOUND)),
    "agent/gemini_native_adapter.py": ((_NATIVE_CHECK_DEF, _GEMINI_HELPERS + _NATIVE_CHECK_DEF),
                                       (_NATIVE_CHECK_RETURN, _NATIVE_CHECK_RETURN_PROXY),
                                       (_THINKING_ARG, _THINKING_ARG_EFFORT),
                                       (_STREAM_OPEN, _STREAM_OPEN_RESEND),
                                       (_GENERATE, _GENERATE_RESEND)),
    "agent/agent_runtime_helpers.py": ((_NATIVE_PROVIDER_GATE, _NATIVE_PROVIDER_GATE_PROXY),),
    "agent/auxiliary_client.py": ((_AUX_CLIENT, _AUX_CLIENT_PROXY),),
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
