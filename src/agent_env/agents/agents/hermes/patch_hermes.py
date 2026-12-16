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
- Files. With ``MCP_FILES_ENV``, set on every Hermes tuned turn, a file an MCP tool returns (an embedded resource's
  blob) is cached under a name ending in its type's extension when its URI's last segment has none (gmail's
  attachments end ``att_0001``), so read_file, which picks its reader by extension, reads a PDF or an Office file
  rather than refusing it as binary. A PDF's tool result also carries each page's text (pdftotext -layout, a block a
  page) and, for a model that takes images in tool results, an image of each of its first 3 pages (pdftoppm, 1568 px
  on the long edge), which Hermes attaches to the result as it does an MCP image: what the neutral harness sends a
  route that takes no PDF files, under its limits. The result is rendered off the MCP loop, as Hermes prepares a
  result's images.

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
# Set ("1") for every Hermes tuned turn: the files an MCP tool returns go as MCP_FILES below says.
MCP_FILES_ENV = "AGENTENV_HERMES_MCP_FILES"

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

# Files an MCP tool returns. The name Hermes caches an embedded file under, and its tool result.
_RESOURCE_NAME_DEF = "def _mcp_resource_filename(uri: str, mime_type: str) -> str:\n"
_MCP_FILES_HELPERS = ('''# agent-env (the agent's patch_hermes.py): Hermes tuned's MCP files, for a turn whose environment sets
# __MCP_FILES_ENV__=1, and Hermes' own handling without it. An embedded file is cached under a name ending in its
# type's extension, which read_file reads a file by, and a PDF's result carries each page's text and images of its
# first pages, as the neutral harness (psi-neutral-harness v24, "PDF pages") sends a tool's PDF to a route that takes
# no PDF files: pdftotext -layout, a block a page, then pdftoppm images under the same limits.
_AGENTENV_TYPE_EXTS = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}
_AGENTENV_PDF_PAGE_IMAGES = 3  # neutral: a tool's PDF gets images of its first min(100, PSI_KEEP_IMAGES=3) pages
_AGENTENV_PDF_PAGE_SIDE = 1568  # neutral: PSI_PDF_PAGE_IMAGE_SIDE, the long edge; Hermes' embed edge is the same
_AGENTENV_PDF_TIMEOUT_S = 60  # neutral: PSI_FILE_READ_TIMEOUT_S, for each of pdftotext and pdftoppm
_AGENTENV_PDF_MEMORY = 1 << 30  # neutral: _PSI_PDF_MEMORY, their address space
_AGENTENV_PDF_PNG_MAX = 3 * 3_750_000  # neutral: a page image's file at most three times its image byte cap
_AGENTENV_PDF_LIMITS = ("import os, resource, sys\\n"
                        "for which, n in ((resource.RLIMIT_FSIZE, int(sys.argv[1])), (resource.RLIMIT_AS, int(sys.argv[2]))):\\n"
                        "    try:\\n        resource.setrlimit(which, (n, n))\\n"
                        "    except (ValueError, OSError):\\n        pass\\n"
                        "os.execv(sys.argv[3], sys.argv[3:])\\n")


def _agentenv_mcp_files() -> bool:
    import os
    return os.environ.get("__MCP_FILES_ENV__") == "1"


def _agentenv_is_pdf(raw: bytes) -> bool:
    """A PDF by its bytes, as the neutral harness tells one (its label can say anything)."""
    return b"%PDF-" in raw[:1024]


def _agentenv_resource_filename(uri: str, mime_type: str, raw: bytes) -> str:
    """Hermes' name for an embedded file (``_mcp_resource_filename``), on a Hermes tuned turn ending in its type's
    extension when it has none or one of another type (gmail's attachment URIs end ``att_0001``): a PDF's by its bytes,
    any other file's by its MIME type. The name as Hermes gives it for an unknown or generic type."""
    name = _mcp_resource_filename(uri, mime_type)
    if not _agentenv_mcp_files():
        return name
    mime = "application/pdf" if _agentenv_is_pdf(raw) else _base_mime(mime_type)
    ext = _AGENTENV_TYPE_EXTS.get(mime) or (mimetypes.guess_extension(mime) if mime else None) or ""
    if not ext or ext == ".bin":
        return name
    from pathlib import PurePosixPath
    if PurePosixPath(name).suffix.lower() == ext or mimetypes.guess_type(name)[0] == mime:
        return name
    return name[:150 - len(ext)] + ext


def _agentenv_pdf_tool(exe: str, args: list, fsize: int):
    """``exe`` (pdftotext or pdftoppm) on ``args`` under the neutral harness's limits: ``fsize`` bytes a file written,
    _AGENTENV_PDF_MEMORY of address space, _AGENTENV_PDF_TIMEOUT_S."""
    import subprocess
    import sys
    return subprocess.run([sys.executable, "-I", "-c", _AGENTENV_PDF_LIMITS, str(fsize), str(_AGENTENV_PDF_MEMORY),
                           exe, *args], capture_output=True, timeout=_AGENTENV_PDF_TIMEOUT_S, check=False)


def _agentenv_pdf_text(path: str, cap: int) -> tuple[list[str], str]:
    """The PDF's pages' text by pdftotext (-layout, UTF-8, Unix line ends), each page's lines right-stripped, read up to
    4 bytes a kept character, and why it stopped early ("" when it didn't); ValueError saying why it can't be read."""
    import os
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("pdftotext")
    if not exe:
        raise ValueError("there is no pdftotext here")
    limit = 4 * cap + 4096
    try:
        with tempfile.TemporaryDirectory(prefix="agentenv-pdf-") as d:
            out = os.path.join(d, "out.txt")
            run = _agentenv_pdf_tool(exe, ["-layout", "-enc", "UTF-8", "-eol", "unix", path, out], limit)
            raw = b""
            if os.path.exists(out):
                with open(out, "rb") as fh:
                    raw = fh.read(limit)
    except subprocess.TimeoutExpired:
        raise ValueError(f"extracting its text took over {_AGENTENV_PDF_TIMEOUT_S} s") from None
    except OSError as exc:
        raise ValueError(f"pdftotext couldn't run ({type(exc).__name__}: {str(exc)[:200]})") from None
    stopped = ""
    if run.returncode != 0:
        if not raw.strip():
            why = " ".join(run.stderr.decode("utf-8", "replace").split())[:200] or f"exit {run.returncode}"
            raise ValueError(f"pdftotext couldn't read it ({why})")
        stopped = ("its text passed the most Hermes keeps of a result" if run.returncode == -25
                   else f"pdftotext stopped (exit {run.returncode})")
    pages = raw.decode("utf-8", "replace").split("\\f")
    if pages and not pages[-1].strip():
        pages.pop()  # pdftotext ends each page with a form feed
    return ["\\n".join(line.rstrip() for line in page.splitlines()).strip("\\n") for page in pages], stopped


def _agentenv_pdf_pngs(path: str, count: int) -> list[bytes]:
    """The PDF's first ``count`` pages (fewer when it has fewer) as PNG bytes by pdftoppm, the long edge
    _AGENTENV_PDF_PAGE_SIDE px; ValueError saying why when it makes none."""
    import os
    import re as _re
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("pdftoppm")
    if not exe:
        raise ValueError("there is no pdftoppm here")
    made: dict[int, bytes] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="agentenv-pdf-pages-") as d:
            run = _agentenv_pdf_tool(exe, ["-png", "-scale-to", str(_AGENTENV_PDF_PAGE_SIDE), "-f", "1", "-l", str(count),
                                           path, os.path.join(d, "page")], _AGENTENV_PDF_PNG_MAX)
            for entry in os.listdir(d):
                if m := _re.fullmatch(r"page-0*(\\d+)\\.png", entry):
                    with open(os.path.join(d, entry), "rb") as fh:
                        made[int(m.group(1))] = fh.read()
    except subprocess.TimeoutExpired:
        raise ValueError(f"rendering its pages took over {_AGENTENV_PDF_TIMEOUT_S} s") from None
    except OSError as exc:
        raise ValueError(f"pdftoppm couldn't run ({type(exc).__name__}: {str(exc)[:200]})") from None
    pngs = []
    for i in range(1, count + 1):  # the pages in order, up to the first one it didn't make
        if i not in made:
            break
        pngs.append(made[i])
    if not pngs:
        why = " ".join(run.stderr.decode("utf-8", "replace").split())[:200] or f"exit {run.returncode}"
        raise ValueError(f"pdftoppm couldn't render it ({why})")
    return pngs


def _agentenv_pages_phrase(first: int, last: int) -> str:
    return f"page {first}" if first == last else f"pages {first} to {last}"


def _agentenv_pdf_pages(path: str, image_paths: Optional[list]) -> str:
    """What a Hermes tuned turn adds to a PDF's line in its tool result (``_render_mcp_resource_block``): a label, then
    each page's text, a block a page ("[Page 2 of 9]" when there are more than one), at most Hermes' cap on an MCP
    result, and after each of the first pages a MEDIA: line naming its image. The images are cached and added to
    ``image_paths``, which Hermes attaches to the result, in that order, for a model that takes images in tool results
    (``_mcp_result_with_native_images``); there are none for another model, nor without ``image_paths``. The label says
    which pages have images and why the others don't."""
    try:
        pages, stopped = _agentenv_pdf_text(path, _MCP_HARD_RESULT_CAP_CHARS)
    except ValueError as exc:
        return f"\\n[Its text couldn't be extracted: {exc}.]"
    n, want, why = len(pages), 0, ""
    if image_paths is None:
        why = "this read carries no images"
    else:
        try:
            from tools.vision_tools import _should_use_native_vision_fast_path
            takes_images = _should_use_native_vision_fast_path()
        except Exception:  # Hermes' own gate fails closed too
            takes_images = False
        if not takes_images:
            why = "this model takes no images in tool results"
        else:
            want = min(_AGENTENV_PDF_PAGE_IMAGES, n)
            if want < n:
                why = f"Hermes tuned sends images of a PDF's first {want} pages, as the neutral harness does a tool's"
    paths: list[str] = []
    if want:
        try:
            for png in _agentenv_pdf_pngs(path, want):
                cached, _ = _write_block_cache("cache_image_from_bytes", "PDF page image", "image", png, ext=".png")
                if cached is None:
                    why = "its page images couldn't be cached"
                    break
                paths.append(cached)
        except ValueError as exc:
            why = str(exc)
    k = len(paths)
    if image_paths is not None:
        image_paths.extend(paths)
    blocks, blank = [], 0
    for i, body in enumerate(pages, 1):
        if not body.strip():
            blank += 1
            body = ("(no text on this page: likely a scanned image; its image follows)" if i <= k
                    else "(no text on this page: likely a scanned image, not shown)")
        blocks.append((f"[Page {i} of {n}]\\n{body}" if n > 1 else body) + (f"\\nMEDIA:{paths[i - 1]}" if i <= k else ""))
    if not n or (blank == n and not k):
        return (f"\\n[It has no text layer ({n} pages, likely scanned images), and no page images"
                + (f": {why}" if why else "") + ".]")
    if n == 1:
        label = "[PDF, 1 page: its text" + (", and an image of the page, attached after this result.]" if k else
                                           (f" (no page image: {why})" if why else "") + ".]")
    elif k >= n:
        label = f"[PDF, {n} pages: the text of each page, and an image of each page, attached after this result in order.]"
    elif k:
        label = (f"[PDF, {n} pages: the text of each page, and an image of {_agentenv_pages_phrase(1, k)}, attached after "
                 f"this result in order; {_agentenv_pages_phrase(k + 1, n)} {'is' if k + 1 == n else 'are'} text only: "
                 f"{why}.]")
    else:
        label = f"[PDF, {n} pages: the text of each page" + (f" (no page images: {why})" if why else "") + ".]"
    text = "\\n\\n".join(blocks)
    if len(text) > _MCP_HARD_RESULT_CAP_CHARS:
        text, stopped = text[:_MCP_HARD_RESULT_CAP_CHARS], f"at {_MCP_HARD_RESULT_CAP_CHARS:,} characters, Hermes' cap on an MCP result"
    if stopped:
        text += f"\\n[Its text stops here: {stopped}. The saved file has the rest.]"
    return f"\\n{label}\\n{text}"


''').replace("__MCP_FILES_ENV__", MCP_FILES_ENV)
_RESOURCE_RENDER_DEF = 'def _render_mcp_resource_block(block, server_name: str = "") -> str:\n'
_RESOURCE_RENDER_DEF_PAGES = ('def _render_mcp_resource_block(block, server_name: str = "", '
                              'image_paths: Optional[list] = None) -> str:\n')
_RESOURCE_CACHE_NAME = "raw_bytes, _mcp_resource_filename(uri, mime),"
_RESOURCE_CACHE_NAME_TUNED = "raw_bytes, _agentenv_resource_filename(uri, mime, raw_bytes),"
_RESOURCE_SAVED = ('    return f"[MCP resource saved to {path} ({kind}, {len(raw_bytes)} bytes) — read it with read_file or '
                   'terminal tools]"\n')
_RESOURCE_SAVED_PAGES = ('    saved = f"[MCP resource saved to {path} ({kind}, {len(raw_bytes)} bytes) — read it with '
                         'read_file or terminal tools]"\n'
                         '    if _agentenv_mcp_files() and _agentenv_is_pdf(raw_bytes):\n'
                         '        try:\n'
                         '            return saved + _agentenv_pdf_pages(path, image_paths)\n'
                         '        except Exception as exc:  # agent-env: the saved file still carries it\n'
                         '            logger.warning("MCP PDF pages failed: %s", exc)\n'
                         '            return saved + f"\\n[Its pages couldn\'t be read: {type(exc).__name__}.]"\n'
                         '    return saved\n')
# The tool handler: the result's images list reaches the PDF's renderer, and on a Hermes tuned turn the result is
# rendered off the MCP loop (a PDF's pages are read there), as Hermes prepares a result's images off it.
_HANDLER_IMPORT = "    _truncate_mcp_text_result)\n"
_HANDLER_IMPORT_TUNED = "    _truncate_mcp_text_result, _agentenv_mcp_files)\n"
_RENDER_BLOCK = "or _render_mcp_resource_block(block, server_name)\n"
_RENDER_BLOCK_IMAGES = "or _render_mcp_resource_block(block, server_name, image_paths)\n"
_RENDER_RESULT = ("            image_paths.clear()\n"
                  "            return _render_call_tool_result(result, server_name, image_paths)\n")
_RENDER_RESULT_OFF_LOOP = ("            image_paths.clear()\n"
                           "            if _agentenv_mcp_files():  # agent-env: a PDF's pages are read in it\n"
                           "                return await asyncio.to_thread(_render_call_tool_result, result, server_name, "
                           "image_paths)\n"
                           "            return _render_call_tool_result(result, server_name, image_paths)\n")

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
    "tools/mcp_tool_content.py": ((_RESOURCE_NAME_DEF, _MCP_FILES_HELPERS + _RESOURCE_NAME_DEF),
                                  (_RESOURCE_RENDER_DEF, _RESOURCE_RENDER_DEF_PAGES),
                                  (_RESOURCE_CACHE_NAME, _RESOURCE_CACHE_NAME_TUNED),
                                  (_RESOURCE_SAVED, _RESOURCE_SAVED_PAGES)),
    "tools/mcp_tool_handlers.py": ((_HANDLER_IMPORT, _HANDLER_IMPORT_TUNED),
                                   (_RENDER_BLOCK, _RENDER_BLOCK_IMAGES),
                                   (_RENDER_RESULT, _RENDER_RESULT_OFF_LOOP)),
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
