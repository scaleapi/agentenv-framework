# agentenv-framework-protocol

Open data-plane protocol and server SDK for agent environments. Install it with
`uv add agentenv-framework-protocol` or `pip install agentenv-framework-protocol`; the import
package is `agentenv_protocol`.

An environment author writes a class with decorated methods and serves it:

```python
import base64
import json
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse
from urllib.request import urlopen

from pydantic import Field
from agentenv_protocol import (
    AgentEnvEnvironment, DataPart, FilePart,
    environment_card, reset_data, add_data, get_data, tool,
)


@environment_card(name="slack")
class SlackEnv(AgentEnvEnvironment):

    def __init__(self):
        self.channels, self.messages = {}, []

    @reset_data
    async def _reset(self):
        self.channels.clear(); self.messages.clear()

    @add_data
    async def _add(self, parts):
        # Seeds arrive as an inline DataPart (live deploy) OR a FilePart whose
        # file carries inline bytes, a file:// URI (a staged file or an exported
        # bundle) or an https:// URL (a signed URL, when agent-env can't stage the
        # file). Handle all four — dropping the FilePart branch makes bundles load empty.
        for p in parts:
            if isinstance(p, DataPart):
                payload = p.data
            elif isinstance(p, FilePart):
                f = p.file
                if getattr(f, "bytes", None) is not None:
                    payload = json.loads(base64.b64decode(f.bytes))
                elif urlparse(f.uri).scheme in ("http", "https"):
                    with urlopen(f.uri) as response:
                        payload = json.loads(response.read())
                else:
                    payload = json.loads(Path(urlparse(f.uri).path).read_bytes())
            else:
                continue  # TextPart / unknown — nothing to load
            self.messages.extend(payload.get("messages", []))

    @get_data
    async def _state(self):
        return [DataPart(data={"channels": list(self.channels.values()), "messages": self.messages})]

    @tool(name="{environment_name}_send_message")
    def send_message(
        self,
        channel: Annotated[str, Field(description="Channel to post to.")],
        text: Annotated[str, Field(description="Message text.")],
    ) -> str:
        """Send a message to a channel."""
        self.messages.append({"channel": channel, "text": text})
        return "ok"


if __name__ == "__main__":
    SlackEnv().serve()
```

`@tool` methods are registered as real MCP tools on the FastMCP app at mount and advertised
under the card's `capabilities.tools` (name, description, signature-derived `inputSchema` —
`Annotated[..., Field(description=...)]` param descriptions included). `{environment_name}` in a
tool name is resolved to the card's name at mount, so a shared mixin or base class can declare
environment-prefixed tools without knowing the name at class-definition time; any other unresolved
`{...}` token raises. Duplicate tool names raise at construction. Names must also differ across the
servers an env deploys behind one gateway: if two serve a name, the gateway serves none of their
tools and the deploy fails naming it, so prefix with `{environment_name}` when servers may share one.

`@tool(..., hidden_by_default=True)` makes being hidden a fixed property of the tool, for plumbing a
task drives (a trigger's tool action, a simulated party) that the agent under test must not see. The
tool is listed with `_meta` `{"agentenv.io/hiddenByDefault": true}` (`HIDDEN_BY_DEFAULT_META_KEY`),
and the gateway hides it from every role, in its MCP `tools/list` and `/step`, until a tool-access
step names it. Steps that name it show and hide it as they do any tool. Steps for every tool
(`tools: "*"`) never show it, but as with any tool they replace earlier steps: one for a role clears
that role's earlier named steps, and a full reset (`role: "*", tools: "*"`) clears all of them, so
grant a hidden tool after such steps. Trigger tool actions call it as usual.

A config extension can reveal hidden tools the config it applies makes usable: its reply carries
`"reveal_tools": [names]`, the tools as the server lists them, and `apply_server_config` then names
them for every role (`role: "*"`), as a tool-access step would, so the agent under test sees them too.
A missing, `null` or empty list reveals nothing; any other value that is not a list of tool names (or
names `"*"`) fails the step. A later full reset (every tool, every role) hides them again. Because the
reveal names every role, it also re-enables a revealed tool for a role an earlier step denied it to. Only
a step that names the tool hides it from one role: a step for every tool skips tools listed hidden by
default, in either order. To keep a revealed tool from a role, deny that tool by name after
`apply_server_config`.

A tool's successful result can ask the gateway to call the same server later, for something the
server does at a time of its own (a scheduled message posted at its time) that no tool call would
otherwise mark. Its `_meta` `"agentenv.io/deferredCalls"` (`DEFERRED_CALLS_META_KEY`) is a list of
`{"key", "at", "call", "report_as"}`: `at` an RFC 3339 instant with an offset, `call` and
`report_as` each `{"tool", "arguments"}`. The gateway takes the key off the result, so no caller sees
it, and schedules each entry once per server and `key` (one its server declares again while pending
or done is ignored). When the gateway clock reaches `at` (its virtual time while armed, wall UTC
while not) it calls `call.tool` as the role that made the declaring call, as it makes a live call
(under the consistent mode's lock, its write attributed to it). After a transport failure it calls
again: five attempts in all, 1, 2, 4 and 8 s apart, each of which first reopens the server's session
if it must (retrying the connection for about ten seconds), so against a server that stays down the
call fails about 51 s after its first attempt (as observed). So make that tool idempotent (and
`hidden_by_default`, as plumbing). Unless the result is an error, the gateway hands its triggers that
result as that role's call of `report_as.tool` with `report_as.arguments`; a trigger action's own
call provokes no trigger, and neither does one it declares. `GET /triggers/state` lists each under
`deferred_calls` (`due` marks one the clock has reached that is still to make, which settle checks
wait for), and counts the earliest still to make in `next_event_at`. Behind no gateway, or one that
ignores the key, nothing calls it, so a server still acts by itself once the time has passed (on its
next read, say).

`@tool(..., defers=Defers(call=..., report_as=..., using=...))` builds that declaration for you, and
the tool returns its reply as before:

```python
from agentenv_protocol import DeferredCall, Defers, tool

@tool(hidden_by_default=True)
def deliver_reminder(self, reminder_id: str) -> str: ...

@tool(defers=Defers(call="deliver_reminder", report_as="send_notification", using="_reminder_delivery"))
def schedule_reminder(self, event_id: str, remind_at: str) -> str: ...

def _reminder_delivery(self, arguments: dict, result) -> DeferredCall | list[DeferredCall] | None:
    if not result.get("ok"):
        return None
    return DeferredCall(key=result["reminder_id"], at=result["remind_at"],
                        arguments={"reminder_id": result["reminder_id"]},
                        report_arguments={"event_id": arguments["event_id"]})
```

After each successful call of the registered tool, the SDK calls `self.<using>(arguments, result)`
with the call's arguments and the tool's result: a JSON text reply parsed to its dict or list, a dict
as is, a `CallToolResult`'s `structuredContent` or else its text so parsed, anything else as it is.
Each `DeferredCall` it returns becomes one entry, with the named tools as its `call` and `report_as`;
`at` is an aware datetime, epoch seconds or an RFC 3339 string with an offset, declared in UTC. The
reply's content and structured content are unchanged, and the entries join any `_meta` it has. An
error reply declares nothing, and a declaration that fails (`using` raises, or returns a wrong type,
an empty key or an `at` without an offset) is logged and left out rather than breaking the reply.
The method called in process still returns its plain value. The mount raises unless `call` is a
`hidden_by_default` tool and `report_as` a tool the environment serves (by served name,
`{environment_name}` resolved), and `using` a plain method; the card lists both tools under the
tool's `defers`.

`@tool(..., annotations={"readOnlyHint": True}, structured_output=True, meta={...})` lists the tool
with MCP `ToolAnnotations`, an output schema and `_meta`, on mcp's FastMCP and on fastmcp alike.
`structured_output` follows mcp's FastMCP (None derives an output schema from the return annotation
where it can, False lists none); a tool returning `Annotated[CallToolResult, Model]` sends its
result as is, image blocks included, and is listed with `Model`'s schema. An environment chooses
at mount which of its `@tool` methods it serves, and with which descriptions, by overriding
`served_tools(tools)`. After the mount, `env.mounted_card()` is the card the application serves, and
`await env.update_tool(name, description=...)` changes a served tool's description on it and in
`tools/list` alike, on both FastMCPs.

`AgentEnvStarletteApplication` mounts the same handler onto a Starlette/FastAPI app instead of
FastMCP; since those apps have no MCP tool registry, constructing one with `@tool` methods
raises.

### Errors

Raise `AgentEnvError(code, message, *, retryable=False, applied="no", hint=None, status=400)` to
answer a caller with a code rather than a crash. From an `@extension` method it answers with
`status` and the body `{"ok": false, "error": {code, message, retryable, applied, hint?}}`; from a
`@tool` it answers `isError` with `"<code>: <message> (<hint>)"` as the text, the hint left out when
there is none, and the same fields as the structured content. `applied` says whether the call's effect happened (`yes`, `no`, or `unknown`
when it may have been delivered before something failed), and callers retry on their own only when
`retryable` is true and `applied` is `no`. Any other exception in an extension still answers
`extension_failed` with status 500, now with `applied: "unknown"`. On the client side,
`invoke_extension` raises `ExtensionCallError`, an `httpx.HTTPStatusError` carrying `code`,
`detail`, `retryable`, `applied` and `hint`; a body without those fields, such as a proxy's error
page, leaves `code` None and `applied` `unknown`.

### Who is calling

A tool that needs the caller declares a parameter annotated `ToolContext` (any name) and receives
it on every call. The SDK fills it, never the client: it is absent from the advertised
`inputSchema` and from `tools/list`. Tools that declare no such parameter are registered unchanged.

```python
from agentenv_protocol import ToolContext

    @tool(name="{environment_name}_list_inbox")
    def list_inbox(self, ctx: ToolContext) -> list[dict]:
        """Messages addressed to the caller."""
        return [m for m in self.messages if m["to"] == ctx.caller.role]
```

`ctx.caller.role` is the role the agent was deployed with, as the gateway forwarded it (`None` when
nothing was forwarded; the gateway's `default` role counts as nothing). It is the caller's side's
assertion, trusted exactly as far as that side is: behind a gateway it is the gateway's view of the
agent it deployed; a caller that reaches the server directly chooses it in `AgentEnv-Role`. It says
whose data a call acts on, not that the caller was authenticated, so a server exposed to untrusted
direct callers keeps access control on its own boundary. `ctx.caller.session` tells
callers apart when the gateway shares one connection to the server. `ctx.tool`, `ctx.arguments`
and `ctx.call_id` describe the call. Code that runs on behalf
of the call without a parameter of its own, such as a database method, reads the same object through
`ToolContext.current()`, which returns an empty context outside any call. The binding is per call
and follows the request's task, so concurrent callers never see each other's context. It is made
at FastMCP's own tool dispatch, for which `mcp` 1.x offers no public hook, and the mount refuses an
app without one, so a server that mounted is a server whose tool calls are bound.

To answer a call before the tool runs, override `on_tool_call(self, context)`: return `None` to let
it proceed, or an `mcp.types.CallToolResult` (`isError=True` for a refusal) to send that as the
tool's reply. An `@extension` method may declare the same parameter; it is filled from the request's
`AgentEnv-Role` header. It may also declare a parameter annotated `starlette.requests.Request`, which
gets the HTTP request itself, its headers say, and stays out of the advertised schema. Code that acts as a caller outside any dispatch, such as a test calling a
handler directly or a seeding script, binds a context it builds:
`with bound(ToolContext.as_caller("alice")): ...`.

## Serving

`serve()` builds the FastMCP app via `create_fastmcp_app()`, which encodes the agent-env deploy
contract once — the name resolution order (`ENVIRONMENT_NAME`, which agent-env sets to the env's
registered name, then `@environment_card`'s name, then the class name; `SERVICE_NAME` is no
longer consulted), `MCP_HOST`/`MCP_PORT`
binding (default 18765), DNS-rebinding protection off (gateways reach servers by compose
hostname, which mcp's localhost-only default allowlist rejects), and the AgentEnv mount — then
runs `streamable-http`. Pre-declared card content is more `@environment_card(...)` kwargs — any
`EnvironmentCard` field (keys are validated at decoration time); an undecorated class defaults
its card name to the class name. To mutate
the app before serving (extra imperative tools, custom routes), call `create_app()` first — it
returns the app un-served.

An environment that already owns its FastMCP app keeps full control: construct and configure
`self.mcp` yourself, then `mount(self.mcp)` — `serve()` runs it as-is (mounting first if you
haven't) and never alters a caller-built app's settings.

```python
@environment_card(name="legacy")
class LegacyEnv(AgentEnvEnvironment):

    def __init__(self):
        self.mcp = FastMCP("legacy")   # yours: settings, guards, extra routes
        self.mount(self.mcp)


LegacyEnv().serve()  # or run your app your own way; mount() alone is enough
```

The composition style — no base class, just
`AgentEnvFastMCPApplication(environment_card=card, handler=handler).add_routes_to_app(app)` —
remains fully supported; the base class is sugar over it.

A FastMCP-backed card declares its MCP endpoint in `additionalInterfaces` when it is mounted:
`{"url": <path>, "transport": "mcp"}`, where the path is the app's `streamable_http_path` (`/mcp`,
`MCP_PATH`, unless configured); a FastMCP-shaped app that does not expose that setting declares no
entry. That is the streamable-HTTP endpoint, which `serve()` runs by default and agent-env deploys
against; an app served over another transport, such as SSE, must declare its own entry. A card
that already declares an interface with the `mcp` transport (`MCP_TRANSPORT`) keeps it; interfaces
with any other transport are kept beside the SDK's entry. Card URLs are paths, relative to the
address the card was fetched from. On the client side, `client.mcp_path(card)` returns the
declared path, or `/mcp` for a card without one.

A composed card, such as a gateway's, nests each backing environment's card under
`children_environments`, its `url` and endpoints rooted at the route the composer serves it at,
and its `environment_name`: the name the child env is registered as, which its own card's `name`
needn't be. A lookup by name finds a child by its `environment_name`, else, from a composer that
states none, by its card's `name` (`ChildEnv.known_as`).
`client.children(card)` returns each as a `ChildEnv` (its `name`, `url` and `card`, with its
`extensions`, `operations` and `serves(method)`, and `base_url(address)`, its data plane resolved
against the composed card's address). Two children may share a name, as a website and an MCP
server can, so `client.child_at(card, url)` finds one by its url or route; `client.child_named(card,
name)` raises `AmbiguousChildError` for a shared name, and `client.find_child` returns the first.
`client.serves(card, method)` says whether a card serves a data-plane method by its declared
`operations`, None for a card that declares none.

The client enables TCP keepalive on each `data/add`, `data/get`, and `data/reset` connection, a
proxy's included, so it can stay open while the environment prepares a reply. Where supported, probes
start after 30 seconds of inactivity. Each socket uses the keepalive settings its kernel accepts.
These calls use HTTPX's usual proxy and TLS settings.

Extensions are invoked from what the card advertises. `client.find_extension_method(card, uri,
method)` returns one advertised method, whose `endpoint` is the method's own or else the
extension's, and `client.invoke_extension(base_url, card, uri, params, method=...)` calls it with
its HTTP verb. Without `method`, `invoke_extension` calls the first method listed; an extension
with several methods, such as a gateway's `urn:agentenv:clock/v1`, should always be called by name.

An extension with several methods is served by giving each handler an `op`. Handlers sharing a URI
merge into one card entry, each method under `params.methods.<op>` with its own verb and endpoint,
by default `/agentenv/ext/<extension>/<op>`, where `<extension>` is the URN's name without
`urn:agentenv:` and the version. Extension-level params, such as features and limits, come from the
environment's `extension_params(uri)`, merged beside `methods`. A declaration-only extension, a
promise with params and no handler like `intake/v1`, is returned from `declared_extensions()`.
Two handlers for one method, or a handler without `op` on a URI another handler also serves, are
refused at mount.

An environment chooses at mount which of its `@extension` handlers it serves by overriding
`served_extensions(extensions)`: an extension it leaves out is not served, and of one served with
`op`, only the methods its returned descriptor still lists under `params.methods`.
`served_operations(operations)` chooses the data-plane methods (`data/add` and the others it
marks) the same way. Either hook returning something with no handler is refused at mount.

```python
@extension("urn:agentenv:computer-display/v1", op="get", method="GET")
async def display_get(self) -> dict: ...

@extension("urn:agentenv:computer-display/v1", op="set")
async def display_set(self, width: int, height: int) -> dict: ...
```

### Framework-only routes and the control token

Everything an environment serves but its MCP endpoint and its card is agent-env's own: the data
plane, every `@extension` route and the tool-access routes. When agent-env deploys an environment
that takes one, it boots it with a per-deploy token in `AGENTENV_CONTROL_TOKEN`
(`CONTROL_TOKEN_ENV`), and the SDK then refuses a call to those routes that doesn't carry it as
`Authorization: Bearer <token>`, answering 401 with the code `unauthorized` before the route runs.
The MCP endpoint and the card stay open, so an agent reaches the environment's tools as before and
nothing else. Without the variable, as when the environment runs on its own, every route is open.
`control_guard()` wraps a route an environment adds itself the same way, as a computer driver does
its `/svc/<app>/` routes.

On the client side each call takes `headers`, and `client.control_headers(token)` builds them.
Code that names none runs under `client.authorized({env_url: client.control_headers(token)})`:
within it, a call to an address under `env_url` sends those headers. agent-env runs every task
step, a verifier's `verify` included, under such a grant for each environment it deployed.

The env gateway agent-env deploys in front of an environment's servers takes the same token in the
same header, but for now checks it only on tool access (`POST /tools/disable`, `POST /tools/enable`)
and on the writes of triggers and notifications (`/triggers/register`, `/triggers/remove`,
`/triggers/clear`, `/notifications/config`, `/notifications/take`, `/notifications/clear`). A call to
one of those without it gets 401 and `{"ok": false, "error": "this route takes the env's control
token"}`. Its other routes, the clock's writes, the state reads, `/svc` and `/agentenv` among them,
stay open while callers outside agent-env use them without the token. No card, the gateway's or an
environment's, marks which routes take it: a client sends the token to every route but the MCP
endpoint and the card, and an open route ignores it.

### Tool access without a gateway

An environment agents reach directly, with no gateway in front, can enforce per-role tool access
itself: set `tool_access = True` on the class. It then filters `tools/list` and refuses `tools/call`
(`permission_denied`) by the caller's role, read from `AgentEnv-Role` or a gateway-stamped `_meta`
role, and serves `urn:agentenv:disable-tool/v1` and `urn:agentenv:enable-tool/v1` at the gateway's
paths (`POST /tools/disable`, `POST /tools/enable`) with its bodies (`{role, tools: [...] | "*"}` to
`{role, disabled, allowed}`) and its rules, hidden-by-default tools included. So agent-env's
`modify_env_tool_access` step works on such an env unchanged. A call with no role is `default`, as
at the gateway.

Where the binding lives depends on the app. On mcp's own FastMCP it wraps the tool manager's dispatch; on the standalone `fastmcp` package it joins the app's middleware chain as the outermost layer, so a handler's own middleware runs under it too. An app with neither seam mounts unbound, with a warning, unless a tool declares a `ToolContext` parameter or the handler defines `on_tool_call`: then the mount is refused rather than serving an empty caller.

### Tools served on another server's behalf

An environment can serve tools another server defines, each with that server's own schema:
`forwarded_tools()` returns `ForwardedTool(tool, call, annotations, output_schema)` entries, where
`tool` is an `EnvironmentTool` carrying the other server's `inputSchema`, and `call` takes the
call's arguments as keywords, untouched, and returns that server's `CallToolResult`, which reaches
the caller as it is. An `output_schema` is listed as the tool's `outputSchema` and isn't checked
here, so `call` answers every result, its errors too, in a shape that schema admits. They're listed
on the card beside the `@tool` methods, chosen by `served_tools` and under tool access like them;
one named like another tool is refused. They need mcp's FastMCP. The cua-driver driver serves
cua-driver's own tools this way.

### Resources

Mark a method that serves MCP resources with `@resource`; an env may mark several, and each read
calls the method, which returns text or bytes. The URI decides what's served:

```python
@environment_card(name="orders")
class Orders(AgentEnvEnvironment):
    @resource("docs://orders/refund-policy", mime_type="text/markdown")
    def refund_policy(self) -> str:
        """When a refund is allowed and who approves it."""
        return POLICY.read_text()

    @resource("orders://{order_id}")
    async def order(self, order_id: str) -> str:
        return json.dumps(await self.db.order(order_id))

    @resource("skill://upstream/{file}", listed=lambda env: UPSTREAM["resources"])
    async def upstream_file(self, file: str) -> str:
        return await read_upstream(f"skill://upstream/{file}")
```

- A fixed URI is one resource. Its name defaults to the method's name and its description to the
  docstring.
- A template such as `orders://{order_id}` is an MCP resource template; the method takes its parts.
- A template with `listed` serves the resources `listed` returns, each as MCP lists one (`uri`,
  `name`, `description`, `mimeType`), and only those. Each is read through the method with its
  URI's parts. That's how an env serves another server's resources from a list: the cua-driver
  driver serves cua-driver's skill files this way.

A URI served twice, a listed URI that doesn't match its template, and a method that doesn't take
exactly the template's parts are refused. Resources need mcp's FastMCP.

### Instructions at connect

An MCP server may answer `initialize` with `instructions`: how to use it, which a client may put in
the agent's context, as Claude Code does. Mark the plain method that returns them with
`@server_instructions`:

```python
@environment_card(name="orders")
class Orders(AgentEnvEnvironment):
    @server_instructions
    def how_to(self) -> str:
        return "Look an order up with get_order before refunding it; refunds can't be undone."
```

They're read once, when the SDK builds the app (`create_app`, `serve`, `create_fastmcp_app`), and
every session gets the same text. An env has at most one such method. An app you build yourself
and pass to `mount` keeps its own instructions: set them when you construct it.

### Getting part of the data

A `@get_data` handler that takes a `paths` parameter returns only the data under the paths a caller
names (`client.get_data(base_url, paths=[...])`), and is called with None when the caller names
none. A handler without one answers `invalid_params` to a call that names paths, rather than
returning everything.

### A skill for agents

An env can hand agents a skill: a SKILL.md an agent reads before it uses the env. Mark the method
that writes it with `@agent_skill`; it returns the skill's description and its markdown body,
sync or async:

```python
@agent_skill
def guide(self):
    return "How to place and track orders.", "# The shop\n\nPlace orders with `place_order`.\n"
```

The card then declares `urn:agentenv:skill/v1` (`SKILL_EXTENSION_URI`), whose `get {name}`
answers `{name, description, skill_md}`, the shape `skill-config/v1` takes, with the frontmatter
written under the name the caller gives; a name that isn't lowercase letters, digits and single
hyphens, up to 64, is refused `invalid_argument`. A skill with other files beside its SKILL.md
returns them as a third value, `{relative path: text}`, and `get` answers them as `files`.
agent-env's `add_skills` step installs it on an agent through `env_ids`, named after the env's
environment name, a skill with files as a bundle of them; for an env behind a gateway, whose card
nests its servers' cards, it installs each server's skill under that server's name.

### Uploading an export through a grant

An export too large to return from `data/get` can go straight to the caller's object store. A
`@get_data` handler that takes a `write_namespace` parameter is advertised under
`urn:agentenv:data-objects/v1` (`DATA_OBJECTS_EXTENSION_URI`), and a caller may then send a
`transfers.WriteNamespaceGrant` with the call: `client.get_data(base_url,
write_namespace=grant)`. The handler is called with the grant, or with None when the caller
sent none. It uploads under the grant with `transfers.NamespaceUploader` and answers with
`uploaded_file_part(path, name=..., mime_type=...)`, where `path` is relative to the grant's
`root_path`; the caller reads it back with `uploaded_object_path(part)`, which refuses a path
outside the root. A handler that cannot use the grant (its export outgrows the grant's limits,
say) answers as it would without one.

```python
from agentenv_protocol import AgentEnvEnvironment, DataPart, environment_card, get_data, uploaded_file_part
from agentenv_protocol.transfers import NamespaceUploader, WriteNamespaceGrant


@environment_card(name="slack")
class SlackEnv(AgentEnvEnvironment):
    @get_data
    async def _state(self, write_namespace: WriteNamespaceGrant | None = None):
        bundle = self.write_bundle()  # a Path
        if write_namespace is not None and bundle.stat().st_size <= write_namespace.max_object_bytes:
            await NamespaceUploader(write_namespace).upload("slack.zip", bundle)
            return [uploaded_file_part("slack.zip", name="slack.zip", mime_type="application/zip")]
        return [DataPart(data=self.state())]
```

A handler that takes a `write_object` parameter (a `transfers.WriteObject`) is handed one object to
upload its export to, named by the caller; it uploads with `transfers.upload(write_object, path)`,
which sends a parts grant's ranges in parallel, and answers with `uploaded_object_part(uploaded,
name=..., mime_type=...)`, read back with `uploaded_object(part)`. Such a handler is declared under
`urn:agentenv:transfers/v1` (`TRANSFERS_EXTENSION_URI`) with the write grant kinds it uploads
through, `{"write": [...]}`: `http-put` and `http-put-parts`, after `http-post-policy` when it also
takes `write_namespace`. `client.write_kinds(card)` reads them, taking a card without the declaration
to accept `http-post-policy` alone when it advertises `DATA_OBJECTS_EXTENSION_URI`, and nothing
otherwise; a caller sends only a grant whose kind the card lists.

```python
from agentenv_protocol import AgentEnvEnvironment, DataPart, environment_card, get_data, uploaded_object_part
from agentenv_protocol.transfers import WriteObject, upload


@environment_card(name="github")
class GithubEnv(AgentEnvEnvironment):
    @get_data
    async def _state(self, write_object: WriteObject | None = None):
        bundle = self.write_bundle()
        if write_object is not None and bundle.stat().st_size <= write_object.max_bytes:
            uploaded = await upload(write_object, bundle)
            return [uploaded_object_part(uploaded, name="github.zip", mime_type="application/zip")]
        return [DataPart(data=self.state())]
```

Dependencies are intentionally light (`pydantic`, `starlette`, `httpx`) so the package can be added to environment server images without pulling a heavier framework — `mcp` is imported lazily inside `create_fastmcp_app()` and is deliberately not a dependency.

## Calling an env's tools

A loop of your own, such as a trainer's rollout or an eval harness, reaches an env's tools through `ToolSession`. It
is an MCP client for the env's streamable-HTTP endpoint, written on `httpx`, so it works wherever this package
installs, whichever `mcp` version the loop's own environment pins.

```python
from agentenv_protocol import ToolSession

async with ToolSession(mcp_url=mcp_url, role="alice@example.com") as session:
    tools = await session.list_tools()                 # EnvironmentTool: name, description, inputSchema
    result = await session.call_tool("slack_send_message", {"channel": "general", "text": "hi"})
    print(result.text, result.isError)
```

- **The URL:** `mcp_url` is `DeployedEnv.mcp_url` in agent-env, or the address a card was fetched from joined with
  `client.mcp_path(card)`.
- **Sessions:** a `ToolSession` is one MCP session, and calls on it may run concurrently. `async with` opens and ends
  it; `open()` and `close()` do the same for a session held across calls. A tool tells sessions apart by
  `ctx.caller.session`: the session's id when the server is reached directly, or, behind a gateway, a key the gateway
  gives each session. A session belongs to the event loop that opened it, and using or closing it on another raises
  `RuntimeError`, so a caller with a synchronous API runs all of a session's calls on one loop of its own.
- **Roles:** `role` is sent as `AgentEnv-Role` (`ROLE_HEADER`) and says who the caller is. A gateway lists only the
  tools that role may use, answers a call to a hidden one with an error result, and forwards the role to the servers
  behind it; a server reached directly reads the header itself. Either way a tool reads it as `ctx.caller.role`
  ([Who is calling](#who-is-calling)), where `default`, like no role, is `None`. `headers` adds any others: a
  gateway that requires role tokens serves a role other than `default` to a client that also sends the role's
  token in `AgentEnv-Role-Token`, which the env's deployer gives it.
- **Errors:**
  - A tool that fails, or a call the server refuses (a tool hidden from the role, or an `on_tool_call` refusal),
    returns a result with `isError` set and the server's text.
  - `ToolSessionError` means the request failed at the MCP level: a JSON-RPC error, an HTTP error status, a reply
    that can't be read, or a session the server no longer knows. After a restart, the env's state is usually gone too.
    Only the server the session talks to reports this: a gateway reconnects to a child that restarted and retries the
    call, and a stateless server has no session to lose, so neither restart raises anything.
  - `httpx.TransportError` means the connection failed, and `TimeoutError` that a request outlived `timeout`
    (600 s by default, the gateway's own limit on a tool call).
  - `ToolSession` retries nothing. A call that raised may still have run on the server, or may yet run: a request
    stalled on a bad link can arrive after the client has given up. So after any failed call the env's state is
    unknown; read it back (`data/get`) or end the episode.
- **Tools:** `list_tools()` returns the tools the role may use as `EnvironmentTool`, the type a card's
  `capabilities.tools` holds. Each `inputSchema` is the JSON Schema a model API takes as the tool's parameters.

## Website readiness

`agentenv_protocol.website` is the one definition of whether a website env is healthy. A site's card advertises
`urn:agentenv:website/v1`'s `ready` (`WEBSITE_READY_OP`), a GET answering a `WebsiteReadiness`: `ready`, a boolean,
`problems`, what keeps it from being ready, and optionally `waited_s` since its server started and the `timeout_s` it
may take (`SITE_READY_TIMEOUT_S` when it says nothing), which is how long a deploy waits for it. A
`WebsiteEnvironment` answers from its `@ready_check` methods, run at once, each within `CHECK_TIMEOUT_S` and a plain
`def` in a worker thread, and from `@website(ready_timeout_s=...)`; it serves no separate health path. The model is
strict about `ready` and `problems` (`"yes"` is no `ready`) and ignores fields it doesn't know, so a reader keeps
reading a newer site. A server whose card has no `ready` is still read at its health path (`DEFAULT_HEALTH_PATH`
unless it names one), which is deprecated. Everything that judges a site reads it through these helpers: agent-env's deploy,
`DeployedEnv.readiness()`, and the conformance checker's `health`, which fails an answer that isn't a
`WebsiteReadiness`.

```python
from agentenv_protocol.website import env_readiness, website_readiness

site = await website_readiness(base_url, card)   # WebsiteReadiness, or None for a card without ready
env = await env_readiness(gateway_url, env_card)  # WebsiteReadiness of every site of the env
print(env.ready, env.problems)                    # False ['shop: seeded']
```

- **One site:** `website_readiness(base_url, card, *, timeout=READY_TIMEOUT_S, headers=None)` asks the site as its card
  advertises `ready`. It raises httpx's error when the site can't be reached, `ExtensionCallError` for a non-2xx
  answer and `ValueError` (pydantic's `ValidationError`) for an answer that isn't a `WebsiteReadiness`.
- **An env:** `env_readiness(base_url, card, ...)` asks, at once, the card itself when it advertises `ready` (a single
  site's card), and every child under a composed card's `children_environments` that does, its endpoints rooted at
  `base_url` as a gateway's are. A child's problems are prefixed with its name (`shop: seeded`); one that can't be
  asked, or answers no `WebsiteReadiness`, is a problem itself. A card or child without `ready`, an MCP server's or an
  older site's, isn't counted, so an env with no site serving it is ready with no problems.

## Websites with tools

A website env may also be an MCP server, so an agent can act on a site through tools as well as its pages. Give a
`WebsiteEnvironment` `@tool` (or `@resource`) methods, as an MCP env has; they need the `mcp` package. The site then
serves them at `/mcp` (streamable HTTP) beside its pages, `@api` routes and data plane, and its card declares that
endpoint as its `mcp` interface (`additionalInterfaces`) and lists the tools under `capabilities.tools`. A site without
tools serves no `/mcp` and declares no interface; `serves_mcp()` says which a site is.

```python
@environment_card(name="shop")
@website(domains=["shop.example"], static="dist")
class Shop(WebsiteEnvironment):
    @tool()
    def place_order(self, item: str, ctx: ToolContext) -> str:
        """Place an order for item, as the caller."""
        ...
```

A tool runs in the site's process, so it changes what its pages show and what `data/get` returns, and it reads the
universe's time (`self.now()`) as a page's request does. The gateway reads each site's card when it starts, and serves
the tools of a site whose card declares an `mcp` interface as it does an MCP env's: listed to agents with the rest,
called with the caller's role in `ToolContext`. The site's `/mcp` is one of the paths its card advertises, which its
browsing route (`/website/<name>/`) never reaches. `python -m agentenv_protocol.website.conformance` checks a declared
endpoint (`mcp`): it answers `initialize` and lists the tools the card does.

## Live websites

A live site is a real one, such as github.com, that a task puts in a multi env beside synthetic sites. Its server serves
none of its pages: the real site does, and the computer reaches it over its own network. The server holds what agentenv
knows of the site: its card, a data plane that seeds and reads the task's account through the real site's API, `ready`
saying the account works, and `session`, the account's cookies and local storage, which `browser_sign_in` loads into the
browser.

```python
from pydantic import BaseModel, SecretStr
from agentenv_protocol.website import WebsiteEnvironment, ready_check, session_state, website


@website(domains=["github.com"], live=True, allow_hosts=["*.githubassets.com", "api.github.com"])
class GitHub(WebsiteEnvironment):
    class Settings(BaseModel):
        token: SecretStr                  # in env.toml as a secret:KEY or env:NAME reference

    @ready_check
    def account_works(self) -> bool:
        ...                               # the API answers for self.settings.token

    @session_state
    def account(self, user: str | None) -> dict:
        ...                               # {"cookies": [...], "local_storage": [...]} that sign a browser in
```

- **Its names:** `domains` are the real site's, where start tabs may open and `browser_sign_in` sets the session's
  cookies. `allow_hosts` are the other hosts its pages reach, such as its assets and API. A computer whose network is an
  allowlist may reach both; one that allows every host is left as it is. A name a synthetic site of the run also claims
  is that site's.
- **Its card:** `website/v1` says `live` (`WEBSITE_LIVE_PARAM`) and `allow_hosts` (`WEBSITE_ALLOW_HOSTS_PARAM`) beside
  `domains`, and names no routes. The server serves no `/api/session` page route. `@website` refuses a live site
  with no domains or a static folder, and `allow_hosts` on a site that isn't live.
- **Its session:** the method marked `@session_state` answers `session {user}`. A live site must mark one, since only
  the real site's cookies sign a browser in to it. Each cookie carries no domain and a `max_age`, as a synthetic
  site's does.
- **Settings:** any site may declare `Settings`. A deploy hands them to its server in `WEBSITE_SETTINGS_ENV`, a JSON
  object, and the site reads them as `self.settings`, unless it has a member of that name of its own. A `SecretStr`
  field's value in env.toml is a `secret:` or `env:` reference, which agentenv resolves only as it writes the server's
  container, and every record shows it as withheld.
- **The run:** a run that deploys a live site is marked live. The deploy record says `live`, and the run's metadata lists
  its live sites with `reproducible: false`, because the real site may change between runs.

A third-party site is an app someone else wrote, such as a web store, that serves its own pages, wrapped so agentenv
deploys it like any site. `ForwardingSite` runs in the app's container beside it: it answers the card, the data plane
and `website/v1` itself, and forwards every other request to the app.

```python
from agentenv_protocol.website import ForwardingSite, session_state, website


@website(domains=["store.localhost"], builtin_routes=False, clock="real", ready_timeout_s=600)
class Store(ForwardingSite):
    upstream = "http://127.0.0.1:80"      # the app, in the same container
    ready_path = "/admin"                 # ready once the app answers this below 500
    sign_in_headers = ("X-Auto-Login",)   # only the site's own calls send these; logged with values removed

    @session_state
    async def signed_in(self, user: str | None) -> dict:
        answer = await self.ask_app("/admin", headers={"X-Auto-Login": "..."})
        ...                               # return the cookies the app answered with
```

- **Forwarding:** a request goes to the app as it came: its method, the site's own path with its encoding intact (an
  escaped `/` stays escaped, and a forwarded prefix is taken off), its query, the `Host` the browser named and its
  body, streamed, with no header or cookie of the forwarder's own. The hop-by-hop headers and `sign_in_headers` stay
  behind. The answer comes back as the app gave it, streamed and still encoded, a redirect unfollowed, but a cookie
  the app ties to one of the site's names (`Domain`) comes back the host's alone, as agentenv sets a sign-in's
  cookies, so a sign-in replaces the app's session cookie rather than setting a second one beside it. An app not
  answering is a 502 (`upstream_unavailable`). It forwards HTTP alone, and refuses a WebSocket with close code 1011.
- **`builtin_routes=False`** serves none of agentenv's own site routes, so `/api/session` reaches the app too, and the
  card names no `session_path` or `session_cookie`. Any `WebsiteEnvironment` may set it.
- **`clock="real"`** declares a site that keeps real time, as an app that reads the system clock does: its card serves
  no `clock/v1`, its `website/v1` params say `clock: "real"` (`WEBSITE_CLOCK_PARAM`), its answers carry no
  `X-Universe-Now`, and `sync_env_clock` passes it over. The conformance check skips its two clock checks.
  `@website` refuses `clock_patch` with it, since there's no universe time to put in a page.
- **Its data plane:** the app keeps its own data, so the site serves `data/get` alone, which exports nothing. It takes
  no load and can't reset: agentenv's reset passes over a card serving no `data/reset`, and the conformance check
  passes a card serving `data/get` alone once `data/get` answers.
- **Its session:** `@session_state` signs the browser in with whatever cookies the app sets, for example from one
  server-side request carrying a sign-in header, which `sign_in_headers` then keeps the browser from sending. The
  card names them too (`WEBSITE_SIGN_IN_HEADERS_PARAM`), so should a browser's request carry one, the browser's
  network log, and so `network.har`, keeps it with its value taken out.
- **Its own calls:** `ask_app(path, method=..., headers=..., content=...)` asks the app as the site does, under its
  first name as `Host`, through the forwarder's client, which keeps no cookie and follows no redirect. Its session
  and ready checks use it, as `ForwardingSite`'s own ready check does.
- **Its names:** an app with a fixed base URL answers any other `Host` with a redirect to its own name. A browser
  reaches it by that name alone, the site proxy naming it, and the conformance check's `any_host` passes `/` redirecting
  to one of the card's `domains` as it does `/` serving HTML.

## Computer drivers

A computer driver is what runs inside a computer an agent uses through screenshots and input, or
beside a device it reaches (see Where it runs below). Write
one as a `ComputerDriverEnvironment` subclass from `agentenv_protocol.computer`, which needs the
`computer` extra (`pip install 'agentenv-framework-protocol[computer]'`: mcp, uvicorn, Pillow and PyAV).
The driver marks the methods that capture the screen and send input; the base class serves the
computer contract from them, so the tools, results and errors can't drift from it. A complete
driver for an X11 desktop is agent-env's reference driver, in its
[`drivers` bundle](https://github.com/scaleapi/agentenv-framework/tree/main/src/agent_env/drivers).

```python
from agentenv_protocol.computer import (
    ComputerDriverEnvironment, Display, computer_driver,
    capture, click, display, drag, press, scroll, type_text,
)


@computer_driver(name="my-driver", supports=[{"os": {"type": "linux", "display": ["x11"]}, "arch": ["amd64"]}])
class MyDriver(ComputerDriverEnvironment):
    buttons = ("left", "right")       # features, on the card
    max_click_count = 2
    screenshot_delay_ms = 300         # how long after an input its screenshot is taken

    @display
    async def size(self) -> Display: ...                    # width, height, scale
    @capture(display="x11")
    async def grab(self): ...                               # the whole display, native resolution
    @click
    async def click_at(self, x, y, button, count, modifiers): ...
    @drag
    async def drag_along(self, path, button, duration_ms, modifiers): ...
    @scroll
    async def scroll_at(self, x, y, direction, amount, modifiers): ...
    @type_text
    async def type_in(self, text): ...
    @press
    async def press_keys(self, keys): ...


if __name__ == "__main__":
    MyDriver().serve()
```

**Operations.** Operations get points in screen pixels, after the base class has mapped, checked
and queued the call, and may be sync or async. `@capture` returns a Pillow image or an
`Image(width, height, data, mode)` (PNG or JPEG bytes, or raw `RGB`, `RGBA`, `BGRA` or `BGRX`
pixels), at the display's size times its scale. Input operations may return an `Effect`.

| Decorator | Required | Gives |
|---|---|---|
| `@display`, `@capture`, `@click`, `@drag`, `@scroll`, `@type_text`, `@press` | yes | the seven `computer_*` tools and `computer/v1` |
| `@set_display` | no, with `display_modes` | `computer-display/v1` `set` (`get` is always served) |
| `@pointer_move`, `@pointer_down`, `@pointer_up`, `@pointer_position` | all or none | `computer-pointer/v1` and its five tools; click and scroll at the pointer |
| `@key_down`, `@key_up` | both or none | `computer-keyboard/v1` and its two tools |
| `@navigate`, `@history`, `@tabs`, `@dialog`, `@upload`, `@page_state` | all or none, for a screen that is a website browser's page | `computer-page/v1` and its five tools; the `page` of every frame |
| `@phone_button`, `@phone_open` | both or none, for a phone's touch screen | `computer-phone/v1`, its `phone_buttons`, and `computer_button` and `computer_open` |
| `@run_in_session` | no; a default on Linux, macOS, Windows and Android | `computer-exec/v1` |
| `@write_files` | no; a default on Linux, macOS, Windows and Android | `data/add` |
| `@read_files` | no; a default on Android | what `data/get` reads in place of the driver's own home |
| `@record` | no | the stream `computer-recording/v1` records from; without it the base class polls `@capture` |

The class is checked when it is defined: a missing required operation, half a group, two methods
for one operation that some platform could both match, or features that don't match the
decorators raise `TypeError`. Predicates (`os`, `distribution`, `version`, `arch`, `display`)
choose a method per platform, read from `/etc/os-release`, the machine and `XDG_SESSION_TYPE` or
`DISPLAY`: `@capture(display="x11")` and `@capture(display="wayland")` can sit side by side. A
driver's own `@run_in_session`, `@write_files` or `@read_files` replaces the base class's default for
its OS. On Linux, macOS and Windows that default acts as the driver's user inside the desktop
session. On Android it goes through adb (`AGENTENV_ADB`, else the `adb` on `PATH`, with adb's own
`ANDROID_SERIAL` and `ADB_SERVER_SOCKET`) as the device's `shell` user under `/sdcard`, and a written
file is announced to the media scanner. The base class keeps its state in `self._computer`
and names its own members `_computer_*` and `computer_*`; a driver that redefines one of them, or
another private member of the base class, is refused when it is defined, so a helper of the
driver's can't silently replace one. What the optional operations give is served only when the
driver has them, through the `served_tools`, `served_extensions` and `served_operations` hooks.

**Where it runs.** A driver runs `inside` its computer, as the session user, unless its class says
`placement = "beside"`. It then runs next to a device it reaches, such as an Android phone over
adb, and passes `__init__` the device's `Platform`, since what it would detect is its own host's.
`computer/v1`'s params carry `placement`. `provider`, a driver the device's provider serves, is
reserved, and a class that names it is refused. agent-env's `computer_driver` env names the placement in its
`env.toml` too, and a put where the two differ is refused.

**What the base class serves:**

- **Tools.** `computer_screenshot` (a frame: `frame_id`, image size, display resolution and scale;
  `region` crops a frame at native resolution), `computer_click`, `computer_drag`,
  `computer_scroll`, `computer_type`, `computer_key` (W3C key names) and `computer_wait`, plus the
  group tools. Every result is structured, with a one-line summary as its text block; input results
  carry `applied`, `delivery` and `others_since_frame`, and `screenshot: true` returns a fresh frame
  taken `screenshot_delay_ms` after the input, so a smooth scroll or the page a key opens, which renders a couple
  of hundred milliseconds after the input returns, shows: the driver class's `screenshot_delay_ms` (500 unless it
  sets its own), or the deploy's setting of that name, 0 capturing at once. A driver's own tools don't wait: they keep
  their own timing. Click and scroll leave out `x` and `y`
  to act at the pointer on a computer with
  `computer-pointer/v1`; elsewhere a call without them is refused `invalid_argument`. With the page
  group, `computer_navigate` opens a URL in the active tab, `computer_history` goes `back`, `forward`
  or `reload`s, `computer_tabs` lists, opens, switches and closes tabs by the browser's own ids and
  answers with the tabs after it, `computer_dialog` answers the page's open dialog and
  `computer_upload` gives its open file chooser files in `~/Uploads`. With the phone group,
  `computer_button` presses one of the device's buttons its card lists (`back`, `home`, `recents`, `power`,
  `volume_up`, `volume_down`; a driver narrows them with `phone_buttons`), and `computer_open` opens an installed
  app, by package name or launcher label, or a URL in the app that handles it.
- **Frames and spaces.** Points are pixels of a named frame (your latest by default), or a
  0..`norm_scale` grid over it with `space: "norm"`. A point outside the frame or the range is
  refused (`out_of_bounds`), never clamped. The last 64 frames are kept, and a frame goes stale
  (`stale_frame`) when the display geometry it was captured at changes. With the page group, every
  frame carries `page`: the active tab's `tab`, `url` and `title`, and the `dialog` (`type`, `message`,
  `default_text`) or `file_chooser` (`multiple`) open on it, which its summary names too.
- **The input queue.** Input calls run one at a time in arrival order; one that waits past
  `queue_wait_s` is refused `input_busy`. Screenshots and waits never queue. While a dialog is open
  on the page, input it blocks (all but `computer_tabs`, `computer_dialog` and `computer_upload`) is
  refused `dialog_open`, with `applied: "no"`.
- **The computer skill.** `computer/v1` declares the seven tools, its params the driver's
  features, among them `screen`: `desktop`, `page` for a driver whose screen is a website
  browser's active tab, which a computer env pairs with exactly one website browser, or `touch` for a phone's,
  whose `keys` are listed and leave out Power and the volume keys, since its buttons are `computer_button`'s, and
  which has no pointer: its `buttons` are `("left",)`, a tap, and it declares no pointer group. Its skill says
  input is touch, and on Android names the phone's ways around. The driver serves its skill through `skill/v1` (an `@agent_skill` handler on the base
  class): a SKILL.md written from the computer as it booted (its platform, session user and home,
  the live screen size, what its input takes, its platform's shortcuts, a distribution's where it
  has its own, as Omarchy does) and ending with the driver class's `notes`, markdown for what its
  card can't say. A driver whose software ships a skill of
  its own returns it from `bundled_skill()` (its description, body and other files), and the
  computer skill leads with it, the computer's part following.
- **Framework extensions.** `computer-ready/v1` (`status`: real checks of the display and a
  capture, the driver's own `ready_checks()`, and one per app on the computer, asked of the app's
  own server (see Computer apps); tools refuse `device_unavailable` until they pass once; a check
  that can't pass again is `final`, and while one fails the status carries `failed`, saying why,
  which `boot.ready()` raises at once rather than waiting out its timeout), `computer-display/v1`, `computer-spaces/v1` (the default space, written into the tool
  descriptions), `computer-keyboard/v1`, `computer-exec/v1` (`run {argv, cwd?, env?, timeout_s?,
  request_id}`: output capped per stream, a repeated `request_id` answered with the first result) and,
  with `recording`, `computer-recording/v1` (below).
- **The data plane.** `data/add` takes file parts that name their path, relative to the session
  user's home, under the `data-objects/v1` marker (`{"path": ...}`), as inline bytes, an https URL,
  or a `transfers.ReadObject` read grant under the marker's `read`, and writes them atomically.
  `data/get` returns the files under the `paths` it's given, relative to the home, or under the
  card's `default_data_paths` when it's given none, inline or uploaded under a `write_namespace`
  grant, leaving out the paths its apps keep their data in. The default paths are `Desktop`,
  `Documents` and `Downloads`, unless the driver class declares its own
  (`default_data_paths = ("Download", "DCIM")`): a tuple of normalized relative paths, checked when
  the class is defined. With `@read_files`, `data/get` reads the files through it. A beside
  driver's recordings, under `.agentenv-recordings`, still come from its own home. An environment
  whose `@get_data` hook takes no `paths` refuses them.
- **The card** (the name from `ENVIRONMENT_NAME`, then `@computer_driver`'s), and per-role tool
  access (`tool_access` is on).

**Errors.** A driver raises the errors table's exceptions, all `AgentEnvError`s:
`InvalidArgument`, `OutOfBounds`, `StaleFrame`, `InputBusy`, `PermissionDenied`, `Unsupported`,
`BackgroundUnavailable`, `TargetUnavailable`, `DeviceUnavailable` and `LimitExceeded` mean nothing
was sent (`applied: "no"`); `Timeout`, `DeliveryFailed` and `Internal` mean it may have been. Any
other exception from an input operation is reported `delivery_failed` with `applied: "unknown"`.

**Settings** reach the driver as one JSON value in `AGENTENV_COMPUTER_SETTINGS`
(`ComputerSettings`): `default_space`, `default_norm_scale`, `queue_wait_s`,
`tap_hold_ms`, `type_delay_ms`, `max_hold_ms`, `layout`, `drag_duration_ms`, `exec_output_bytes`,
`exec_timeout_s` and `screenshot_delay_ms`, which replaces the driver's own. A driver reads them as `self.settings`,
for example its tap hold in `@press`.

Every caller is `default` until agents carry an identity of their own; `caller_identity(context)`
names the caller whose latest frame and others' input a call uses.

`MyDriver.declaration(platform)` returns the card the class serves on a `Platform`, built without
running the driver, its operations or its dependencies.

### Recording the display

Every driver serves `computer-recording/v1`: video of the display, as MP4 (H.264) segments, for the
framework to start and end around the work it wants on record. `recording = Recording(...)` sets its
limits, and `recording = None` turns it off.

```python
from agentenv_protocol.computer import RecordedFrame, Recording, record


class MyDriver(ComputerDriverEnvironment):
    recording = Recording(max_fps=30)      # max_concurrent=2, max_duration_s=86400, max_segment_s=15

    @record
    async def stream(self, hints):         # hints.scope, fps, max_edge, cursor, max_segment_s, directory
        async for image, captured_at in my_screen_stream(hints.fps):
            yield RecordedFrame(image, captured_at)   # a Pillow image or a PyAV VideoFrame
```

- **The stream.** `@record` yields `RecordedFrame`s from a stream the OS pushes, which the base class
  scales, encodes and splits into segments, each frame timed by its `captured_at`; or
  `RecordedSegment`s, files a native recorder finished under `hints.directory`, which it only hashes,
  uploads and lists. The base class closes the stream at `end`. A source that blocks, as most OS
  capture APIs do, goes through `frames_in_thread(frames)`: the generator `frames()` runs in a thread
  of its own, the latest 8 frames wait for the encoder, and it is closed when the recording stops. A
  driver without `@record` records by the base class polling `@capture`, with a pointer drawn at
  `@pointer_position`: the slow path, at most 15 fps.
- **The methods.** `start {request_id, scope?, fps?, max_edge?, cursor?, upload?, annotate?}` returns
  `{recording_id, started_at, format}`; `end {recording_id, upload?, reason?}` closes the last segment
  and returns the manifest; `end_all {reason?}` ends every recording not yet ended, each under the
  grant it started with, and returns `{manifests}`, as the framework does before it resets or tears a
  computer down; `list` (a GET) returns `{recordings}`, each still recording as `{recording_id,
  started_at}`. A repeated `request_id`, or a repeated `end`, answers the same. A start past
  `max_concurrent` is refused `limit_exceeded`; `max_duration_s`, free disk under 512 MB or a stream
  failing for 60 s end a recording by itself.
- **Segments.** A segment closes at `max_segment_s`, when the frame size changes or after a gap in the
  stream. Each uploads as it closes under `start`'s `write_namespace` grant, at
  `<recording_id>/<index>.mp4`, and is then deleted; `end`'s own grant uploads any that missed. With no
  grant they stay under `~/.agentenv-recordings/`. An ended recording's manifest uploads beside its
  segments, at `<recording_id>/manifest.json`, so a reader that didn't end it finds it there.
- **Annotations.** `start` with `annotate`, an object of options (`{}` for none; the card lists those a
  driver takes under its params' `annotate.options`), draws each input over the frames captured while it
  shows, in the colour of the role that sent it (the agent's always the same; another role's picked by its
  name, so it's the same on every recording unless a role that acted earlier there has it): a ring where a click landed, round a
  hollow dot that leaves the pointer's tip in sight (a square for the right button, a ring for each click
  of a double or triple), a trail for a drag, an
  arrow for a scroll, a cross for a move, and a chip for a key chord, typed text as it was typed, and
  each of the driver's own or forwarded tools whose annotations don't say it only reads, by name and
  main argument, unless the driver draws what the call did itself: a tool named in its
  `marks_own_inputs` hands `mark_inputs` the inputs it made, computer/v1 operations with their arguments
  as `act` takes them at points of the display (`("click", (x, y, button, count, modifiers))`), drawn as
  a `computer_*` input is, in the colour of the role that called it (cua-driver's input tools, as each
  reply says it acted; `draws_inputs()` says whether a recording draws any). Where the frames can't show the pointer themselves, as frames polled from captures that
  leave it out do (cua-driver's), a pointer is drawn for each role and pointer that has acted, where its
  last input left it, along a drag's path as it moves, after a fading line from where it jumped: the one
  that moved last at full strength, the others fainter, each named once there are several. Every `computer_*` input is marked
  as `act` delivers it, best effort, and shows on
  every frame while it lasts and on the first one after it however late, as at a low fps. A segment a
  native recorder finished is kept as it came. The manifest's `annotate` is the object the recording
  drew with, and is left out for one that took a native recorder's segments.
- **The manifest** (`RecordingManifest`). Its `segments` (`ManifestSegment`) carry each one's path,
  `started_at` and `ended_at` (its first and last frames' capture times), size, frame count, byte size,
  SHA-256 and whether it uploaded, and `ended_by` says why the recording ended: `end`, `reset`,
  `teardown`, `limit` or `error`. A field it doesn't know is left out.

### Checking a driver: the conformance probe

The probe checks a running driver against the contract through its card, tools and extensions. It
reports each check, and gives each extension the card declares a verdict: verified, unverified or
failed.

```bash
python -m agentenv_protocol.computer.conformance http://localhost:18765 [--level basic|full] [--json report.json]
```

```python
from agentenv_protocol.computer.conformance import run_probe

report = await run_probe("http://localhost:18765", "full")   # a ProbeReport
failed = [c for c in report.checks if c.status == "failed"]
```

The CLI exits 0 when no check failed, 1 when one did and 2 when it can't reach the driver. A
driver booted with a control token is probed with it: `--token`, by default
`$AGENTENV_CONTROL_TOKEN`, or `run_probe(..., token=...)`. Given one, the probe also checks that
`computer-ready`'s status refuses a call without it and with a wrong one.

| Level | Checks | Needs on the computer |
|---|---|---|
| `basic` | P0 ready and a screenshot; P1 the card and tool schemas; P2 native frames, regions and JPEG; P5 refusals and their codes; X the declared extensions (`computer-display`, `computer-spaces`, `computer-keyboard`, `computer-exec`, `data/get`, per-role tool access, the pointer) | nothing |
| `full` | `basic`, then P3 colours land where the mapping says; P4 clicks show their effect; P5 refusals change nothing; P6 typed and pressed keys arrive; P7 scrolls and drags arrive; P9 commands and `data/add` run as one unprivileged user; X pointer and keyboard input, `data/add`, and a recording's segments matching their files with no gap, a repeated `request_id` joining it and `max_concurrent` held, counting the recordings a driver that `list`s them has open already; on a page, X the page tools: a prompt answered, a file uploaded, a reload, navigation, back and forward, and tabs | Linux, `python3` with Tk (on Wayland, with PyGObject and GTK 3 instead; on a page, `python3` and `computer-page/v1`), a 1280x800 screen or larger, `computer-exec` and `data/add` |

At `full` the probe writes the Fixture Desk, a Tk window (`conformance/fixture.py`), and its layout
(`conformance/desk.py`) into `~/.agentenv-probe` with `data/add` and starts it with `computer-exec`. It aims at the boxes the
window's widgets report, reads back what reached them, and then removes the fixture. On X11 the
window is maximized and kept above other windows, raising itself again when one covers it, so a
window an app keeps on top doesn't take the clicks aimed at it; elsewhere it is full screen. When the
fixture can't be staged, the `full` checks are unverified rather than failed.

On a driver whose platform's display is Wayland, the desk is drawn with GTK 3 as a native Wayland client
(`conformance/wayland_fixture.py`, staged beside `desk.py` in the Tk window's place), since Tk runs
only under XWayland. It goes full screen, takes its origin from Hyprland's IPC, keeps the clipboard
through wl-clipboard. There the probe selects a text box's text with GTK's own Ctrl+A rather than
Tk's Ctrl+/.

On a driver whose card says `screen: "page"`, the desk is an HTML page with the same widgets at the
same places (`conformance/page_fixture.py`). The probe starts its server on loopback, which writes
what the page reports to the same files, and opens the desk with `computer_tabs` in a tab of its
own. "Typing leaves the clipboard as it was" fails there when typing arrives as a paste. After the
input checks it checks the page tools against the desk; a browser that answers dialogs itself makes
the dialog check not applicable. It then closes its tab and removes the desk, and the file it put in
`~/Uploads`. The tab that was open before keeps its page and history. The probe leaves out
the checks for an extension the card doesn't declare. P8 is not applicable to a driver without
leasing, and unverified for one with it until the probe has lease checks. The probe calls as the
default role; the tool-access check hides a tool from a role of its own, `agentenv-probe-<random>`,
and gives it back.

### A disk's boot seed

A Linux computer's disk form gets the deploy's environment at boot from a NoCloud seed, a FAT filesystem labelled
`CIDATA` that the launcher writes and the disk's init reads. `agentenv_protocol.computer.seed` defines it. A disk
composed by one agent-env version boots under another's launcher, so the seed carries every version its launcher
writes: version 1 in `user-data`, a later version N in `user-data.vN`, and the oldest it carries in
`agentenv-seed-oldest`. An init reads the newest version it knows, and stops the boot when the seed carries none of
them. Version 1 is `#agentenv-environment`, then `NAME=<value, base64'd>` a line, in byte order; `SAMPLE` and
`SAMPLE_USER_DATA` pin it, for a launcher's writer and an init's reader, wherever either is written, to be tested
against. A change an older init would misread is a new version; one it ignores, such as a new file on the seed, isn't.

## Computer apps

A computer app is software an agent uses on a computer, beside the driver: a desktop app, a service
or both. Write one as a `ComputerAppEnvironment` subclass from `agentenv_protocol.computer`, an
`AgentEnvEnvironment` whose class also says what it is to a computer. Writing one and reading what
it declares need only the plain package: `agentenv_protocol.computer` imports what a driver needs
(mcp, uvicorn, Pillow, PyAV) only when a driver's names are used. On a computer it runs as its own
server, which needs the `app` extra (below).

```python
from pydantic import BaseModel, SecretStr
from agentenv_protocol.computer import (ComputerAppEnvironment, Launch, Packages, Service, computer_app,
                                        install_step, linux)

class LinuxSettings(BaseModel):
    font: str = "DejaVu Sans"

@computer_app(supports=[{"os": {"type": "linux", "display": ["x11"]}, "arch": ["amd64", "arm64"]}])
@linux(packages=Packages(apt=["thunderbird"]), python="requirements.txt",
       services=[Service(name="imap", command="venv/bin/python imap.py")],
       launch=Launch(command=["thunderbird"], window={"class": "thunderbird"}), settings=LinuxSettings)
class MailApp(ComputerAppEnvironment):
    skill = "skill.md"

    class Settings(BaseModel):
        signature: str = ""
        password: SecretStr = SecretStr("")

    class BuildSettings(BaseModel):
        locale: str = "en_US"

    @install_step(scope="session")
    def profile(self) -> None: ...
```

- **`@computer_app`** names the platforms the app supports, as a driver names them, and the
  `permissions` it needs of the computer. Its env.toml names the rest: the app itself
  (`environment_name`), the `computer` and `driver` it deploys alone on, `build_settings`, its
  build settings' values (`build_settings = { locale = "fr_FR" }`), and `[settings]`, defaults for its
  `Settings` each deploy starts from.
- **`@linux(...)`** is how a Linux computer installs it, `Linux`'s fields: `files`, a folder of the app's
  copied under its prefix, which holds the class's file; `packages`, the OS's, as apt takes them
  (`Packages(apt=["name", "name=version", "name/suite"])`); `python`, a requirements file there,
  installed into the venv every app gets beside them; `sources`, extra apt repositories
  (`AptSource`, with a key file in the folder); `downloads`, files fetched by URL and checked by
  sha256 (`Download`); `run`, scripts of the folder run as root or the session user (`RunScript`);
  `services`, programs the computer's init runs from the prefix as the session user; `ports`,
  those it listens on; and `shm_mb`, the shared memory it needs in `/dev/shm`, in MiB, which a
  computer of it gets, the most its apps ask for, where its sandbox can size it (Chrome, say, which
  keeps its renderers' memory there). Packages, requirements and downloads are resolved and fetched once, when the
  computer env is put, and every build installs only those stored files, with the network closed.
  Each value is checked as the class is defined: a URL, a sha256, a path that stays in the folder.
  Installs are exact: apt installs each package without its recommends, and the venv gets exactly
  the wheels resolved for it (`pip install --no-deps`). A requirements file lists everything itself,
  since its lock covers that file alone: a line including another file (`-r`, `-c`), an editable
  install (`-e`), a local path or a local folder of wheels is refused at put.
- **Each OS has its own decorator,** and what differs by OS goes in it: `launch=` always; and
  optionally `skill=`, a file used instead of the class's, and `settings=` and `build_settings=`,
  models whose fields add to the class's `Settings` and `BuildSettings` on that OS. What's on the
  class applies to every OS. `@install(os_type, spec, launch=..., ...)` is the generic form, for an
  OS type a plugin adds, with that OS type's own install model as `spec`; `@linux(...)` is
  `@install("linux", Linux(...), ...)`. `@linux(distribution="omarchy", ...)`, or
  `@install("linux/omarchy", ...)`, declares for one distribution, by its /etc/os-release ID, what
  replaces the OS type's declaration there. On the computer the class reads what's declared for the
  platform its computer was composed for, which the composer sets as `AGENTENV_PLATFORM` for an app
  that declares anything for a distribution, else the one it runs on (`platform.detect()`): its
  distribution's, else its OS type's. An install step or ready check's `os=` names OS types or
  distributions, and one for an OS type runs on all of it.
- **`launch=Launch(...)`** says how it starts in the desktop session: with it (`at="boot"`) or when
  the agent opens it (`"demand"`). `ready=Ready(...)` says when it's ready, within `timeout_s` of its
  launch: a window matching `launch.window` by its class, instance or title (on Hyprland, a Wayland
  app ID or an X window's class, its program's file name, and its title), a port answering on
  loopback, or a command exiting 0. `env` sets variables in the app's environment, over its server's. `@ready_check` marks a method for readiness that needs logic (a
  sync one runs in a thread), and `@install_step(scope=...)` one a computer runs as it installs the
  app, after its run scripts, offline and without the class's `__init__`. Each runs on every OS the
  app installs on, or on those its `os=` names (`@install_step(os="linux")`, `@ready_check(os=[...])`);
  naming one the app declares no install for is refused when the class is read. A step reads
  `self.build_settings`; a deploy's `self.settings` aren't known at build, and reading one raises
  `AttributeError` (`python -m agentenv_protocol.computer.run_install_step <file>:<Class> <method>`).
- **Its skill** is a file of its folder (`skill = "skill.md"`) or an `@agent_skill` method, not both.
- **Its data** is under the `paths` its OS's decorator names, relative to the session user's home,
  none inside another (`@linux(..., paths=["Mail", ".config/mail/accounts.json"])`), or what its own
  `@add_data`, `@get_data` and `@reset_data` hooks serve instead (below).
- **`Settings`** is typed. Its values come from the app env's `[settings]`, then the computer env's
  `settings` beside the app in its `apps` (`apps = [{ env = "mail", settings = { signature = "-- Ada" } }]`),
  then the deploy's `env_params` `app_settings`, each over the one before by top-level field (a table
  or list is replaced whole). Each is checked at put; a required one may be left to the deploy, which
  checks them merged. A computer hands each app its values as one JSON value in `APP_SETTINGS_ENV`
  (`AGENTENV_APP_SETTINGS`, the apps' values by name), and the base class reads its own, by
  `ENVIRONMENT_NAME`, as `self.settings`. A `SecretStr` field is a secret.
- **`BuildSettings`** is typed too: values the app's env fixes in its computer's image, which only
  another image changes, so a deploy can't give one. The composer writes them to
  `.agentenv/build_settings.json` in the app's folder, and the base class reads them, over the
  defaults, as `self.build_settings`, in its install steps and on the computer alike. None is a
  secret, since the image keeps them; `declaration()` refuses a `SecretStr` one.

On a computer each app is its own server: `python -m agentenv_protocol.computer.serve_app
<file>:<Class>`, a program the computer's init runs from the app's folder in the app's venv, which
has the `app` extra (`agentenv-framework-protocol[app]`: mcp and uvicorn). It serves the class's
card and tools on the Unix socket `.agentenv/server.sock` in that folder, with `computer-app/v1`:
the app's `launch` as its params, and the methods `launch` (POST), which starts the app in the
desktop session, and `ready` (GET: an `AppReadiness` of `ready`, `problems`, `launched`, `waited_s`
and `timeout_s`), which runs the app's readiness checks then, at once, each within 10 s. A server
that can't start, or whose start in the session fails (adding the launcher, say), writes why to
`.agentenv/server.failure` in the folder and exits, and the driver reports that in its place. Once
the session is up, the X display when `DISPLAY` names one or on Hyprland its Wayland display and its
IPC, the server adds the app's launcher to the session user's
menu, which runs `python -m agentenv_protocol.computer.launch <folder>` to ask the server, so the
server starts every copy of the app, and launches a `boot` app, once per boot. An app that runs with
no desktop, a website browser alone, gets no launcher. The driver finds each app by the socket in its
folder: the computer is ready once every app's server answers and each `boot` app, and each app with
no launch, says it's ready; a `demand` app counts once something launches it. What the server does
in the session (`agentenv_protocol.computer.session`) is Linux's. On Hyprland it lists windows through
Hyprland's IPC (`hyprctl -j clients`), which sees native Wayland windows and XWayland's alike, where
X's `xprop` sees only XWayland's.

The server serves the app's data plane and its skill. With `paths` alone, `data/add` writes the files
it's given under them and refuses any other path, or one a link leads out of them; `data/get`
returns the files there, a file tree, copied with every process of the app paused (SIGSTOP) so they
are of one moment, and sent from the copy once it runs again; and `data/reset` puts them back as the server found them when
it first started on this boot, which is the app as installed. Hooks serve what they mark instead.
A hook's `data/add` parts come as they were sent, inline or as a read grant, and
`part_bytes(part)` returns a part's bytes either way. Either way the base class takes data calls and
launches one at a time, runs a load and a reset with the app stopped and relaunches it after,
follows a failed load with a reset, and fails a call that runs past `data_timeout_s` (300 s); a sync
hook runs in a thread, which the reset and relaunch after it wait for. An app whose hooks serve an
operation on the running app names it in `data_live` (a website browser's load sets cookies over its
pipe), and the base class doesn't stop it for that one; a reset after such a load that failed still
stops and relaunches it. `_resets_failed_add()` says whether a failed load is followed by a reset at
all, always by default; and `data_keeps_paths` has the server keep the app's paths as installed for a
reset hook of its own, which `app_data.reset(paths)` puts back, as the default reset does. The driver fronts its apps:
its card lists each one's card as a child environment, rooted at `/svc/<app>/`, where it forwards
requests to the app's server, taking the control token:

- every method, its body and the answer's streamed both ways, so a large answer isn't held whole;
- headers passed on but the hop-by-hop ones, those a `Connection` header names and the control token's
  `Authorization`; `Host` as the caller sent it, and in place of any address the caller forwarded,
  the one it reached the driver at: `X-Forwarded-Host`, `X-Forwarded-Proto` and `X-Forwarded-Prefix`
  (`/svc/<app>`), as the gateway sets them;
- WebSockets, relayed to the app's server both ways with the subprotocol it picks until either side
  closes, the other then closed with its code; refused before they open without the token, or with no
  such app or one not answering. The `computer` extra brings `websockets` for this.

An app's `agent_routes` (`/cdp/` for a website browser) are path prefixes of its own server that
agents reach this way without the control token: the driver reads them from the app's card
(`computer-app/v1`'s `agent_routes`) and lets a call under one through, while the app checks it
itself. A path with a `.` or `..` segment, escaped or not, never counts as under one.

Once an agent acts in the computer, by any tool call on the driver's `/mcp` or a call on a route an
app opens to agents, the driver writes `.agentenv/agent-acted` in each app's folder, and
`agent_acted()` reads it from the app's own: a fresh computer starts without it, and an app that resets
removes its own with `forget_agent_acted()`. agentenv's own calls, with the control token, don't count.

`MailApp.declaration()` returns what the class declares, an `AppDeclaration`, which a `computer_app`
env stores (`browser: true` for a website browser), and `python -m agentenv_protocol.computer._declare <folder> <file> <class>` prints it as
JSON, or a driver's `DriverDeclaration`, without the class's own dependencies installed.

### Website browsers

`agentenv_protocol.website_browser.WebsiteBrowserEnvironment` is the computer app class for a Chromium
website browser, run inside a computer or alone. A subclass declares its build as any app does, its
`Launch` running the browser itself. It sets `version`, its build, and `policy_dir`, where that build
reads managed policies; `policies` adds its own over agentenv's, and `profile` is its profile folder
under the session user's home (`.config/chromium` by default), whose contents from its install steps
are the profile's template. The base class adds:

- **Its settings**, `BrowserSettings`, which a subclass's `Settings` extends: `start_urls`, opened in
  tabs at launch, the first active (`["about:blank"]` by default; none may start with `-`); `window`,
  1280 × 800, alone only; `locale`; `time_zone`, set as `TZ` in its launch's `env`; `geolocation` and
  `notifications`, `deny` (the default), which answers a page's prompt for it, or `ask`; and `dialogs`, who
  answers a page's JavaScript dialogs: `agent` (the default), or agentenv, accepting (`accept`, a `prompt()`
  with its default text) or dismissing (`dismiss`) each. Either way agentenv leaves a page that asks before
  it's left (`beforeunload`), so none of its answers blocks a navigation. And `network`, on by default, whether
  `data/get` exports its network log and `browser/v1` `network` reads it.
- **The flags agentenv owns**, after the subclass's command and before `about:blank`, the one tab its command line
  opens: its profile, its
  HTTP cache under `~/.cache` (`--disk-cache-dir`), `--remote-debugging-pipe`, `--no-first-run`,
  `--no-default-browser-check`, `--lang` and, when `/dev/shm` holds under 1 GiB (Docker gives 64 MiB),
  `--disable-dev-shm-usage`, so it keeps its shared memory in files. With
  `AGENTENV_SITE_PROXY` set, it goes out through that proxy, with WebRTC's non-proxied UDP off.
  Alone it bypasses nothing, loopback included; in a computer it bypasses loopback (`127.0.0.1`,
  `[::1]`, `localhost`), so the apps beside it stay reachable while `*.localhost` names still go
  through. Alone, on a computer with no display (`XDG_SESSION_TYPE=none`, a browser computer's), it
  also takes `--window-size` and `--headless=new`, and refuses to start with no proxy.
  `declaration()` refuses a subclass whose command carries any of these, or `--remote-allow-origins`, or
  any other way to open a debugging port.
- **Before each launch** it empties its cache, so no launch inherits another's, and writes the deploy's
  prompt answers into its profile's `Default/Preferences` (`profile.default_content_setting_values`,
  `2` to deny, left out to ask), which it reads as it starts.
- **Alone, no desktop**: its launch matches and waits on no window, its server adds no launcher and,
  without `DISPLAY`, waits for no display, and its ready checks say when it's ready.
- **`write_policies`**, an install step that writes agentenv's unattended-use policies (`POLICIES`)
  and the subclass's to `agentenv.json` in `policy_dir`.
- **A debugging pipe, not a port.** Its server launches it with a new pipe's ends as its fds 3 and 4
  (`session.launch`'s `fds`, moved into place by `computer/_with_fds.py`, run alone with `-I -S`) and keeps the
  other ends as `self.devtools`, a `DevToolsPipe`: `await self.devtools.call(method, params)` returns
  the result or raises `DevToolsError`, and `ConnectionError` with no browser connected. No port
  listens and no `DevToolsActivePort` is written, so nothing else in the computer can reach it over
  CDP. Since only the server that launched it holds the pipe, a server that restarts stops it and
  launches it again, and a launch while it runs, from its menu launcher say, opens another window over
  the pipe rather than a second copy, which would hand its window to the first and exit. The ready check
  `devtools_answers` asks `Browser.getVersion` over the pipe.
- **Its control connection**, `self.control`, a `BrowserControl` over the pipe. At each launch it attaches
  to every page with flattened sessions, telling each page it attached to as it opened, a popup say, to run, and keeps a
  record, `since` its server started: open tabs in opened order, each with its URL and title as the browser has them
  when the record is read (Chrome sends no event for a title), the visible one whose page has focus `active`;
  `closed_tabs`,
  each as of its page's last load, with `closed_at` and
  `closed_by` (`agentenv`, over this connection; `unknown`, anyone else; `exit` or `stop`, when the browser
  ended on its own or its server stopped it); `downloads`, into `~/Downloads`, each with its state
  and, completed, its size and sha256; and `dialogs`, each with its type, message, default text, answer
  and who gave it.
  `hidden_page()` gives agentenv a page of its own for reading state, in no window and never in the record.
- **Its log**, `self.log`, a `BrowserLog` (`agentenv_protocol.website_browser.log`): one entry for each action agents take on it
  and an event each time a tab opens, navigates or closes. Its server writes it, the one writer, to
  `/var/log/agentenv/browser-<name>.jsonl` (its own `.agentenv/` folder when that can't be written), one JSON object a
  line with its `seq` and `at` and one of `action`, `tab`, `outcome` or `reset`. A line's number is taken when what it
  records begins and the line written when it ends, so `log {after}` returns lines in order up to the last whose every
  earlier line is written (`last`), and `last` never moves back. An action still going after 60 s is written by the
  next read as `unfinished`, so it holds back nothing after it, and once it ends an `outcome` line names it (`entry`)
  with what it ended with. A relayed connection's commands reach the browser in the order they came. The file lasts the
  computer's boot, a restarted server carrying on the sequence and the
  browser's own reset (`data/reset`) being a line. A computer's `reset_env` boots it afresh, with a new log, so a task
  that needs the one before takes it first, with `snapshot_env`.
  - **An action** is a CDP command through the relay (`via: "cdp"`, `who` the connection's user, its `connection`
    number, `method`, and the tab its session is on), an op a driver makes for an agent's MCP tool call (`via: "mcp"`,
    `who` the caller's role, `tool`, `call`, `op`), an agent's MCP tool call a driver serves through a CDP user's
    connections, such as Playwright MCP's (`via: "mcp"`, `who`, `tool`, `call`, with no `op`, between `calls/begin`
    and `calls/end`), or an acting op agentenv makes itself (`via: "agentenv"`). A CDP command of a user with such a
    call open names it, `for` its entry, or `for` a list of entries when several are open; the call's entry takes
    the tab its commands acted on, and keeps what it typed only once each typing command of its own found no
    password field focused. Each
    carries `tab`, `url`, `ok` and, failed, `error`, and is marked `acts` or not by its method or op
    (`log.acts`, `ACTING_OPS`): input, navigation, tab commands, `Runtime.evaluate` and `callFunctionOn`, DOM
    writes, faked responses, and viewport and cookie changes act; the rest read. An acting entry keeps its `params`
    (and a tool call's `args`) with what could carry a secret taken out: text typed while a password field has focus,
    as its length; cookie and header values; the values of URL query keys that name a credential; a request's body;
    and each string past 2 KB cut, with its length and sha256. A reading entry keeps none.
  - **A tab event** (`opened`, `navigated`, `closed`) says what caused it: `by: "command"` with the `entry`, `via` and
    `who` of the command that asked for it, and its `for`, matched exactly by the target a new tab's command answers with and the
    loader a navigation's does; `by: "agentenv"`; `exit` or `stop`; or `by: "page"`, with the `after` of the latest
    acting entry on its tab (its opener's, for a popup), for a click that follows a link, a redirect or a page script.
  - A driver passes an agent's tool call to the browser in the `AgentEnv-Tool-Call` header (`tool_call_header`), with
    the caller's `AgentEnv-Role`; the page driver sends it on every call it makes for a tool. `data/get` writes the log
    beside `browser-state.json` as `browser-log.jsonl`, which `data/add` passes over.
- **Its network log** is the one the proxy it goes out through keeps, in the file `AGENTENV_NETWORK_LOG` names
  (`website_browser.network`): on a browser alone routing sites, the shared site proxy's,
  `/etc/agentenv/sites/network.jsonl`, which root keeps and the session user reads; else the base's stand-in's,
  `/var/log/agentenv/network.jsonl`. One JSON object a line, numbered (`seq`) and timed (`at`) as it's written, a
  proxy started again numbering after the file's last: an `open` line once a request has gone upstream or a tunnel
  has opened, and an `end` line, naming the same `id`, once it's answered and done or has failed. The shared site
  proxy keeps each exchange whole: the request as the browser sent it, its headers, the values of the sign-in headers
  a site declares as `<removed>`, and its body up to 10 MB; the answer as the browser got it, its status, its headers
  and, for text, JSON, forms, XML and scripts, its body up to 1 MB, as it came, in base64, any other type's size and
  sha256 alone; a WebSocket's messages and bytes each way; and each tunnel to a live host, refusal and failure. The
  stand-in, which decrypts nothing, keeps each connection: its host, port, address and bytes each way, and a plain
  request's method and URL. A browser on a computer with a desktop has none, since no proxy logs for it and nothing
  names one. When it has one and its `network` setting is on, `data/get` writes it as HAR 1.2, `network.har`,
  which `data/add` passes over: an entry
  for each request and tunnel in the order they started, one still going marked `_open`, bodies decoded from gzip and
  deflate, and br and zstd with the `app` extra's `brotli` and `zstandard`, up to 1 MB, and agentenv's own fields
  named with `_`: `_tunnel`, `_websocket`, `_failed`, `_refused`, `_truncated`, `_sha256`.
- **`browser/v1`** on its card: `chromium` (its `version`), `clock: "real"` and, alone, `window`; `log {after}`
  (GET), framework-only, its log's lines after `after`; `network {after}` (GET), framework-only, its network log's
  lines after `after`, 500 at most and `more` when a read left some; `calls/begin {user, acts?, within_s?}`,
  framework-only, sent with the tool-call header, which begins the entry of an agent's tool call that `user`'s CDP
  connections serve and answers its `entry`, and `calls/end {entry, ok, error?}`, which ends it, a call not ended within
  `within_s` (600 s by default) written as never said to have ended; and
  `record` (GET), framework-only, which returns that record with `launches`, the app server's log of each
  launch (with its cause: `boot`, `server_restart`, `launch`, `data/add` or `data/reset`), each stop it made
  and each exit it didn't, with its exit `code` or the `signal` that ended it, since the computer booted.
  Nothing relaunches a browser that exits on its own: in a computer the agent can, and alone it's an infra
  failure, its ready check false. `page/viewport`, `page/capture` and `page/input`, framework-only, are
  its active tab's page as a page driver sees it: its size, which headless is its window's; a PNG of it,
  or `blank` for a tab that paints nothing within 3 s (1 s with no URL yet), its last capture while
  a dialog keeps it from painting; and CDP input calls (`Input.dispatchMouseEvent`,
  `Input.dispatchKeyEvent`, `Input.insertText`), sent to it in order. Also framework-only, for page
  drivers and agentenv's own steps alike:
  - `navigate {url}` and `history {direction}` (`back`, `forward` or `reload`), in the active tab;
  - `tabs/list`, `tabs/open {url?, background?}`, `tabs/activate {tab}` and `tabs/close {tab}`, by the browser's
    own tab ids. A tab opened with `background` opens behind the active tab, which stays active; otherwise it comes
    to the front. The active tab is the one a dialog is open on, else the visible one whose page has focus (a hidden
    tab's page that had input still says it has focus), else the one agentenv last brought to the front.
    Headless, a tab opened at a URL opens blank and goes there once it's held to the window's size;
  - `dialog/answer {accept, text?}`, the agent's answer to the dialog open on the active tab;
  - `files/choose {paths}`, files in `~/Uploads` for the file chooser open on it, which headless, and so
    alone, it intercepts;
  - `page/state`, the active tab's id, URL and title and the dialog or file chooser open on it.
  - `sites/set {sites}`, the env's own sites, each `{name, domains}`, a `*.` domain matching one label more, which
    the deploy hands it before it launches the browser and its server keeps for every launch after.
  - `cookies/get {urls?}`, `cookies/set {cookies}` and `cookies/delete {name?, domain?, path?}`, on its default
    context, each cookie as Playwright's `storageState` has it, CDP's `Network.Cookie` fields (`name`, `value`,
    `domain`, `path`, `expires`, `httpOnly`, `secure`, `sameSite`), so a storage state exported from Playwright loads
    as is, and a partitioned cookie's `partitionKey` (`{topLevelSite, hasCrossSiteAncestor}`), without which it would
    be another cookie. `get` returns the cookies a request to any of `urls` would send, as Playwright picks them, else
    every one; `set` takes a `url`, or a `domain` and a `path` (`/` by default), and may carry `max_age` in place of
    `expires`: seconds from when it's set, on the computer's clock, which the browser's cookies are judged by. It sets
    them all at once, so a cookie the browser refuses leaves none set. `delete` removes every cookie with all the
    fields it's given, every cookie with none, partitioned or not, and says how many. A cookie refused names its
    fields, never its value;
  - `local_storage/get {origins?}`, `local_storage/set {origins}` and `local_storage/clear {origins?}`, each origin
    as `storageState` has it, `{origin, localStorage: [{name, value}]}`. CDP reaches an origin's local storage only
    through a page of it, so each goes through a hidden page agentenv sends to the origin and serves itself, past any
    service worker of the origin: the site gets no request and runs no script. The origins answered are as the browser
    names them (`https://xn--bcher-kva.de` for `https://bücher.de`). With no `origins`, every origin a page or a
    same-site frame loaded since its server started, and those agentenv set. A cross-site iframe's local storage is
    partitioned under the site that embeds it, and isn't read, as Playwright's `storageState` doesn't read it either.
    Agents' CDP connections see each hidden page come and go as a target of type `other`;
  - `downloads/list` and `downloads/get {guid, write_namespace?}`, a download and, completed, its file: uploaded
    under the `write_namespace` grant when there is one, else inline, as `data/get` returns files. Inline, the whole
    file is read into memory and sent base64 in one answer, so a large one belongs under a grant.

  **Start tabs.** At each launch its start tabs open over its pipe, in a computer and alone alike: the first in the
  blank tab its command line opened, the rest in tabs it opens blank after it, each held to the window's size
  (headless) before it goes to its URL, so its page sees that size from its first script; then the first is brought
  to the front. They load at once, and each settles once it has loaded (its load event fired, its document's final
  status read), once it failed (a network error, or on one of the env's sites, as `sites/set` named them, a 4xx or
  5xx status, which settles it at once), or once it has been waited on: every one settles within the browser's
  ready timeout of its launch, the launch's setup counted against it, a tab on one of the env's sites waited on what's
  left of it and any other on 30 s at most, so `data/reset`, a load and a deploy, which wait that timeout and a margin,
  always get its outcome. Its `start_tabs_loaded` ready check passes once all have settled, so `cdp` and a deploy wait
  for them. `record`'s `start_tabs` keeps each launch's (`StartTabsLaunch`: `at` and its
  `tabs`, each a `StartTab`: `tab`, `url`, `final_url`, `status`, `error`, `load_ms`, `site` — the env's site's
  name, null for a live one — and `outcome`, `loaded`, `failed` or `timed_out`), and `data/get`'s state keeps its
  latest launch's. A deploy of a computer reads them once it's ready, keeps them in its record and fails, naming
  each, if one on the env's sites didn't load; `data/reset` and a load that opens the start tabs again fail
  the same way, while a server's restart only records it.

  The browser's data plane is a file tree, every file by its path under the session user's home:
  - `data/get` returns its state as `browser-state.json` (`BrowserState`: `cookies` and `local_storage`
    as above, `tabs`, `closed_tabs`, `downloads`, `clock`, `real` with its `now`, and `start_tabs`); its
    profile's files,
    each database with its journal or log, copied in one pass with the browser paused once its state is
    read, so the files are of one moment, without caches (`Cache`, `Code Cache`,
    `GPUCache`, the shader and Dawn caches, `CacheStorage`, `ScriptCache`, `Crashpad`) or locks
    (`Singleton*`); and its finished downloads.
  - `data/add` applies such a state while the browser runs, from `browser-state.json` or a data part of
    its shape (`StateToLoad`: `cookies`, `local_storage` and `tabs`; what it records of the past is left),
    after files written by their path: profile files restore the profile to exactly them, with the
    browser stopped and relaunched first, and files under `~/Downloads` and `~/Uploads` land there; any
    other path is refused before anything is applied. A load's `tabs` open in place of the open ones,
    the active one in front; with none, a load that changes cookies or local storage sends the start tabs
    back to their `start_urls`, so a page loaded before it shows it. Once an agent has acted, a load
    can't change the profile or the tabs, the start tabs stay as they are, and a load that fails isn't
    reset: its error says what it had applied.
  - `data/reset` ends every CDP address, puts the profile back as installed, empties `~/Downloads` and
    `~/Uploads`, starts its record over and forgets that an agent acted; its data plane relaunches it at
    its start tabs.

  The record's entries are the models in `agentenv_protocol.website_browser` (`OpenTab`, with the tab that opened
  it as `opener`; `ClosedTab`; `Download`; `Dialog`; `LaunchEntry`; `BrowserRecord`), every field present and null
  until it's known.
  - `cdp {user}`, `user`'s CDP address once the browser is ready, `http_url` to discover from and
    `ws_url` to connect to, both at the address the call reached it at with a token agentenv mints in
    the path: the same one each time it's asked for. Through the driver they're under
    `/svc/<app>/cdp/<token>/`. `user` is a name the caller chooses, an agent's `deploy_agent` step id.
    The server keeps each token in memory and only its SHA-256, with its user and base address, in
    `.agentenv/cdp-tokens.json`, which code in the computer's session can read but not use; an address
    outlives a relaunch of the browser and of the server, and the computer's reset ends it.
- **`browser-recording/v1`** on its card, framework-only: one recording per context, a lease's or the default
  one's. Its params name what it records (`video`, `frames`, `network`, `context`) and its limits (`fps`,
  `max_duration_s`, `max_frames`, `max_open`, `max_children`, `max_objects`).
  `start {request_id, upload, context?, fps?, network?, frames?, max_edge?}` records the lease `context` names, else
  the default context, under the write namespace grant `upload`, a start again with the same `request_id` answering
  the recording it began; `end {recording_id, upload?, reason?}` ends it, under a fresh grant when one is given, and
  answers its manifest (`BrowserRecordingManifest`); `end_all {reason?}` ends every open one. A recording has:
  - **a video** of the tab its context's agent is on, at `fps` (10 by default, 15 at most), encoded as
    `computer-recording/v1`'s is and uploaded a segment at a time under `<recording_id>/video/`. It follows the tab an
    agent last acted on in that context (CDP commands and MCP calls, not agentenv's own), a tab that one opens as
    soon as it opens, which an action begun on the opener before then, as the click that opened it, doesn't take it
    back from, and once it closes the tab followed before it, else the context's newest; it's blank while the
    context has no tab. The browser's own connection screencasts that tab, and captures it instead while it sends no
    frame, as a tab behind another in its window does; `video.followed` says which tab showed when, and how.
  - **its log**: at the end, the lines of its context since its start, actions and tab events on its tabs and a
    scoped connection's actions on none, as `log.jsonl`.
  - **the network log**, by default when the browser keeps one, as a browser alone does and one in a desktop
    computer doesn't (`network` false leaves it out, true refuses a browser with none): the browser's whole log at
    the end as `network.har`, so the start tabs' loads are in it, every context's requests among them; the manifest
    marks it browser-wide, with the log lines written while it ran (`during`) and the leases open meanwhile.
  - **frames**, with `frames` (off by default): a JPEG of the tab the video follows at the start, after each burst of
    an agent's acting entries has gone quiet for 0.5 s and its page has loaded (up to 5 s), and at the end, under
    `<recording_id>/frames/`, keyed to the entries it follows (`after`); a frame it couldn't take is kept with its
    `error`.
  - **children**: a context an agent makes over an address scoped to the recorded context is recorded with it, its
    own video, log and frames under `<recording_id>/contexts/<label>/`, until its context or the recording ends.
  A lease's recording ends with the lease (`context_ended`). The server encodes with PyAV and Pillow, which agentenv's
  chromium installs through its own requirements; an app without them refuses a start. `start_browser_recording` and
  `end_browser_recording` run it, registering everything it uploaded as one file artifact universe, and the end fails
  the run when any of it is missing. The page driver's `computer-recording/v1` is a different recording: the page tab
  as pixel tools see it, across contexts.
- **Its CDP relay**, at those addresses: `json/version` and `json/list` (also with a trailing slash,
  and `json`) answered from the browser, since a browser on a pipe has none, with its WebSocket at the
  address the client reached it at; and `devtools/browser`, where each WebSocket connection gets a
  browser-level session of its own over the pipe (`Target.attachToBrowserTarget`), with its answers
  and the events of its sessions and those it attaches, and no one else's. Only flattened sessions are
  served, as Playwright, Puppeteer and Browser Use use. A token agentenv didn't mint is refused, and
  when the browser goes, each connection is closed with 1012 so its client can connect again.
  A guard sits on every command, a guardrail, since the sandbox's network is the boundary:
  - `Browser.close`, `Browser.crash` and `Browser.crashGpuProcess` are answered `{}` and end only that
    connection, with 1000;
  - `Target.exposeDevToolsProtocol`, `Target.sendMessageToTarget` (only flattened sessions are
    served, whose commands the guard sees), a `Target.createBrowserContext` with its own proxy, and a
    `Page.navigate` or `Target.createTarget` to the browser's own pages (`file:`, `chrome:`,
    `chrome-extension:`, `chrome-untrusted:`, `view-source:`, `devtools:`, and `about:` but
    `about:blank` and `about:srcdoc`) get a CDP error, `agentenv refuses …`;
  - `Browser.setDownloadBehavior` and `Page.setDownloadBehavior` are sent on as agentenv's own, the
    browser's default into `~/Downloads`, keeping only the context and whether to send events;
  - when the deploy answers dialogs, an agent's `Page.handleJavaScriptDialog` is answered `{}` and not
    sent on;
  - a message that isn't a command, an object with a string `method`, and object `params` and a string
    `sessionId` if any, gets a CDP error with code -32600.

  `record` lists each connection as `cdp_connections`: its user, when it opened and when it closed,
  and the first 100 commands the guard refused, changed, answered or closed it on.
  Puppeteer connects by `ws_url`: its `browserURL` drops the address's path.
- **Its skill**: sites by their real names, files to upload in `~/Uploads` and downloads in
  `~/Downloads`, folders it makes.

## Agent trajectories: ATIF

`agentenv_protocol.atif` is the record every agent serves beside its native log, as format `atif/1`:
[ATIF v1.8](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md), Harbor's Agent
Trajectory Interchange Format, plus agentenv's optional `extra.agentenv` profile. A document without the profile is
still correct ATIF that means the same, so Harbor's tools read every document as is. `PROFILE.md` beside the module is
the profile's spec, and `fixtures/` holds its canonical examples. The package needs only the base dependencies.

- **The models** are Harbor 0.26.0's own, vendored in `atif.models` and changed only in import paths (Harbor is
  Apache-2.0; its license is beside them). `python scripts/vendor_atif.py <version>` refreshes them.
- **An adapter** turns an agent's native records into ATIF steps. It's a class declared with `@atif_adapter`, whose
  `@native`, `@aux` and `@finish` methods write through the typed step builder they're handed:

  ```python
  from agentenv_protocol.atif import Adapter, atif_adapter, native

  @atif_adapter(native_format="my-cli-events/1", version="0.1.0", input_includes_cache=False)
  class MyCliAtif(Adapter):
      @native(type="assistant")
      def assistant(self, record, turn):
          turn.message(step=record["id"], text=record["text"])
          turn.step(key=record["id"], model_name=record["model"], input_tokens=record["in"],
                    cache_read_tokens=record["cache_read"], output_tokens=record["out"])

      @native(type="tool_result")
      def result(self, record, turn):
          turn.tool_result(source_call_id=record["call_id"], text=record["output"])
  ```

  The builder closes a step when the next one starts, puts every result in its call's step, writes `prompt_tokens`
  with the cache included, stores media at `media/<sha256>.<ext>`, embeds sub-agents and normalizes timestamps. A
  record no method takes is counted in the root profile. `turn.tool_definitions([...], agent=None)` writes the tools
  the model was offered, in OpenAI's function form, to a trajectory's `agent.tool_definitions`; a later call adds
  tools and replaces those of the same name. A message the harness itself put in the conversation, such as a
  command's output, is `turn.system_message(text=...)`, a `source: system` step of its own. A compaction, a summary
  that replaced the conversation in what the agent sees, is the message of the step of the call that wrote it,
  marked by `turn.compaction(step=..., written_by="assistant" | "harness", trigger="manual" | "auto")`, its usage
  that call's (profile 1.1), with the conversation's `tokens_before` and `tokens_after` when the harness counts them
  (1.2).
- **Ids an endpoint gives again.** A call id is unique across a document, but an endpoint may repeat one, as vLLM
  numbers each response's calls from zero (`functions.<name>:<index>`). `turn.tool_call_id(native_id)` gives the id
  to write such a call under, reserved for it: the endpoint's own, or, once the document holds it or gave it out, its
  first number the document hasn't, `<native_id>#2`, `#3` and on. The call's result names that id, so an adapter keeps
  which of its calls a result answers.
- **Values as agents' records give them.** `timestamp_ms` writes a time given in epoch milliseconds as `timestamp`
  writes one; `decode_base64` and `decode_data_url` give back the bytes of base64 text and of a
  `data:<type>;base64,...` URL, read with `b64decode(validate=True)`, with its media type, for `turn.media`. Each returns None for a value it doesn't read.
- **The runner** (`AdapterRun`, `replay`) feeds one A2A context's records through one adapter instance, a task at a
  time. It writes each task's user step from its `TurnContext`, and the final response once, with the task's
  terminal state on its last step. Its `page()` is the live view, built when it's read: closed steps only, so a
  reader's earlier page is always a prefix of a later one. A step is rendered once a page serves it and kept, so a
  read costs one parse of the document, not a render of every step.
- **Readers** (`load`, `tasks`, `task_document`, `media_paths`, `media_refs`, `strip_profile`, `is_prefix`) take any
  valid ATIF document, with or without the profile, such as a Harbor task's trajectory.json. `task_document` cuts A2A
  tasks out of a conversation's document as a document of their own (`tasks_document` for tasks found without ids), as a
  reader showing one turn shows it. `media_refs` names each place a media
  file is named, with the profile's details for it; `validate(document, media=StoredMedia(sizes))` checks those
  details against files stored beside the document without reading their bytes.

## A2A agent framework

The distribution exposes two unrelated decorators named `extension`:
`agentenv_protocol.extension` declares environment/MCP extensions, while
`agentenv_protocol.a2a_agent.extension` binds an operation handler on an A2A
agent. Import the decorator from the namespace matching the application you are
building.

Install the optional agent dependencies with
`agentenv-framework-protocol[agent]`. The framework generates the Agent Card,
extension routes, A2A task lifecycle, and detached task boundary from one
agent definition:

```python
from agentenv_protocol.a2a_agent import (
    MCP_CONFIG_V1,
    TRAJECTORY_V1,
    TRIGGERS_V1,
    AgentConfig,
    AgentEnvAgent,
    AgentIdentity,
    TaskRequest,
    TaskResult,
    Usage,
    a2a_agent,
    create_app,
    enable,
    serve,
)


class MyAgentConfig(AgentConfig):
    model: str | None = "my-default-model"
    system_prompt: str | None = None
    timeout_seconds: int = 1800


@a2a_agent(
    identity=AgentIdentity(
        name="my-cli-agent",
        description="Runs My CLI",
        version="1.0.0",
        input_modes=("text", "image/png"),
    ),
    config=MyAgentConfig,
    config_description="Configure the My CLI runtime.",
    extensions=(
        MCP_CONFIG_V1,
        enable(
            TRAJECTORY_V1,
            description="Retrieve the My CLI native event trajectory.",
        ),
        TRIGGERS_V1,
    ),
)
class MyAgent(AgentEnvAgent):
    async def run(self, request: TaskRequest[MyAgentConfig]) -> TaskResult:
        execution = await run_my_cli(request)
        return (
            TaskResult.builder()
            .succeeded()
            .add_text(execution.output)
            .session_ref(execution.session_id)
            .usage(Usage(tool_call_count=execution.tool_calls))
            .native_trajectory(format="my-cli-events/v1", payload=execution.events)
            .build()
        )


agent = MyAgent()
app = agent.create_app()  # equivalently: create_app(agent)

if __name__ == "__main__":
    agent.serve()  # equivalently: serve(agent)
```

`AgentEnvAgent` mirrors `AgentEnvEnvironment`: it makes the `run()`,
`create_app()`, and `serve()` authoring surface visible to static type checking.
`@a2a_agent(...)` attaches declarative metadata to that base class; it does not
inject methods dynamically. The concrete `TaskRequest[ConfigT]` annotation on
`run()` provides typed configuration access without repeating the config type
in the base class.
When `AgentIdentity.skills` is omitted, the generated Agent Card advertises an
empty skill list. Declare explicit skills when clients need capability discovery.

The framework derives core A2A capabilities from implemented behavior.
Async-generator `run()` methods advertise streaming; coroutine `run()` methods
do not. Synchronous `run()` methods are rejected at startup. Push notifications
and state-transition history remain `False` until the framework supplies their
required runtime services.
Extensions come from explicit definitions, configured activations, and
decorated handlers in one validated registry, so routes and card advertisement
cannot drift.

`Usage` reports what a task used: `tool_call_count`, `input_tokens`,
`output_tokens`, `total_tokens`, `cost_usd`, the prompt-cache counts
`cache_read_tokens` and `cache_write_tokens`, and `input_includes_cache`, which
says whether `input_tokens` counts both cache counts (`True`), neither
(`False`), or is unknown (`None`, the default). Set the flag whenever you set
the cache counts: a price can't read them without it. `cache_write_ttl_tokens`
counts the cache writes by how long they were kept, by a time of one unit
(`{"5m": 200, "1h": 300}`; `s`, `m`, `h` or `d`), which a price charges at each
time's rate; writes it doesn't count are taken as kept the provider's default
time. Runtime-specific counts go in `provider_details`, but cache counts go in
their own fields. `Usage.from_dict`
reads what `to_dict` wrote under any protocol version, a field it leaves out
being `None` and a key it doesn't know ignored, and `TaskResult.failure(...,
usage=...)` carries usage on a failure as `success` does.

An agent that knows each call's model gives a turn's counts by model in
`Usage.models`, on every turn: one `ModelUsage` per model, with the model's
name as called, its `calls`, its token and cache counts read as `Usage`'s are,
its cache writes by time when the agent knows them, and the agent's own
`cost_usd` for them when it has one. That prices a
subagent on a smaller model, a side call for a title, or a whole turn a CLI
ran on another model at that model's own rate. The rows cover every call the
turn counted; a call the agent can't name goes under the model it was
configured with. A turn without rows is priced at its role's model.

Whoever makes a model call knows what its counts hold, so an agent builds its own
`Usage`. `Usage.from_model_response(usage)` is the default reader for a model
response's own usage, with `input_tokens` counting the cache
(`input_includes_cache` true), for OpenAI's Chat Completions (`prompt_tokens`)
and Responses (`input_tokens`) shapes and Anthropic's:

- An OpenAI count, or a LiteLLM client's, counts the cache its
  `prompt_tokens_details` or `input_tokens_details` names: `cached_tokens`, and
  `cache_write_tokens` beside it.
- Anthropic's `input_tokens` counts neither `cache_read_input_tokens` nor
  `cache_creation_input_tokens`, and neither does the `prompt_tokens` a LiteLLM
  proxy sends with those two beside it, so they're added, to `total_tokens` too.
- A provider's split of its cache writes by how long they're kept (Anthropic's
  `cache_creation`, OpenAI's `cache_write_tokens_details`) is kept in
  `provider_details` and read into `cache_write_ttl_tokens`, by the time each
  count's name holds (`ephemeral_1h_input_tokens`, `ttl_12h_tokens`); so are the
  keys of a usage in none of these shapes, as `unrecognized`. A value that isn't
  a count is left out. A `Usage` built or read without `cache_write_ttl_tokens`
  takes it from such a split in its `provider_details`, else from its rows.

Through a gateway, whether a response's input counts the cache depends on the
model behind it: a LiteLLM proxy's Claude answers through Chat Completions leave
it out, its GPT answers don't. Set `input_includes_cache` per call, never once
per agent.

`run(request)` is the required execution contract. It is an ordinary method
and needs no decorator.

For request-scoped streaming, implement `run()` as an async generator. Yield
`TaskProgress` for informational updates or validated non-terminal A2A status
updates. End every stream with one authoritative `TaskResult`; the framework
closes the generator after that result and owns terminal task state and
persistence. A runtime that already has a final file may return it as a
`FilePart` in the result message. Files created in an agent workspace remain a
runtime/control-plane collection concern rather than an A2A task-result API.

Each `run()` invocation maps to one A2A task execution. Related tasks share a
`context_id`. When a native runtime assigns a different conversation, session,
or thread identifier, return it as `TaskResult.session_ref`; the framework
supplies it as `TaskRequest.session_ref` on the next task in that context.
`session_ref` is SDK-local runtime state and is not added to the A2A wire
protocol. `TaskRequest` and `TaskResult` are framework boundary types; the
executor maps them to and from the wire-level `a2a.types.Task` lifecycle.

`TaskRequest` is a frozen record whose nested JSON values are detached copies.
Its `config`, `mcp_servers`, `cdp_endpoints`, `skills`, `metadata`, and inbound `DataPart.data`
retain their declared `dict`/`list` types, so normal Pydantic serialization,
copying, and `json.dumps(...)` work. `TaskRequest.trajectory` is the exception:
it is the task's live trajectory log, described below. Within `tasks.v1`, new
request fields are additive and have framework defaults. Agent code returns a `TaskResult` through
its factories or builder so additions to the result contract do not break
existing handlers.

Expected execution failures are returned as `TaskResult.failure(code, message)`
and become failed A2A tasks with `error_type`, `error_code`, and `error_message`
in the terminal message. `error_type` is the platform classification
(`agent_error` by default, or explicitly `infra_error` for a retryable
infrastructure failure); `error_code` preserves the author's machine-readable
code. An exception escaping `run()`, an invalid return value, or a
result-mapping failure is logged with a correlation ID and reported as an
`infra_error` with code `framework.unhandled_exception`; raw exception text is
never sent to callers.
Invalid input that prevents task creation returns JSON-RPC `InvalidParams`.
Once a task exists, setup failures—including config construction—also produce
a terminal failed task rather than leaving it submitted or working.
A successful `TaskResult` must contain at least one text, file, or data part;
the framework rejects empty successes rather than emitting an ungradeable task.
The SDK does not retry tasks.

A client that gives up on a task sends `tasks/cancel`. The framework marks the
task canceled and cancels `run()`, which gets `asyncio.CancelledError` at its
next `await`. A process `run()` started keeps running unless `run()` stops it,
so kill it before re-raising. Trajectory events it appended, including any it
appends while cleaning up, are kept, and its log ends `canceled`.

#### The control token

agent-env deploys each agent with a token of its own in `AGENTENV_CONTROL_TOKEN`
(`CONTROL_TOKEN_ENV`), and sends it on every call to the agent's extension routes
in the `AgentEnv-Control-Token` header (`CONTROL_TOKEN_HEADER`;
`client.control_token_headers(token)`), never in `Authorization`, which a front
door may claim. When the application starts serving, under `serve()` or any ASGI
server that runs its lifespan, it takes the token out of the environment, so the
CLIs and tools the agent runs never inherit it, and from then on every extension
operation refuses a call without it with a 401, before its body is read, and logs
the refusal. `/a2a`, the card, `/health`, staging and the peer-agents MCP endpoint
stay open. An agent deployed without a token, or an application that isn't served,
answers anyone, as before.

An agent that serves its `/ext/*` routes by hand adds `ControlTokenMiddleware`
(`Middleware(ControlTokenMiddleware)`), which takes the token the same way and
guards every `/ext/` path but staging and the peer-agents MCP endpoint.

An agent installed into a running container (`install/v1`) gets its token when its
declaration lists it in `optional_params` (`optional_params_host` for a host
install): the installer exports it to every install command as
`AGENTENV_CONTROL_TOKEN`, and the agent's install writes it where the agent's
server reads its environment. An optional param is never a `{placeholder}`, so an
installer that doesn't know it still installs the agent, without a token.

#### Live trajectories

A runtime that sees its native events as they happen appends each complete
event to `request.trajectory` and enables `TRAJECTORY_V1` with `live=True`:

```python
@a2a_agent(identity=..., extensions=(enable(TRAJECTORY_V1, live=True),))
class MyAgent(AgentEnvAgent):
    async def run(self, request: TaskRequest[MyAgentConfig]) -> TaskResult:
        request.trajectory.set_format("my-cli-events/1")
        execution = await run_my_cli(request, on_event=request.trajectory.append)
        return TaskResult.text(execution.output)
```

`append(event)` takes a JSON object and serializes it at once, so an event
never changes after it is appended and a read never returns part of one. It does
no I/O; call it from one thread at a time. After the task ends the log refuses
further events. `set_format` names the events' versioned format, which readers
use to parse them; call it before the first `append`, which otherwise raises.
Once an event is appended the format cannot change.

The framework keeps each task's log and serves it while the task runs. When the
result carries no `native_trajectory`, the log is the task's final trajectory:
the completed-task reads `{task_id}` and `{task_id, objects}` return it as a JSON
array. A `native_trajectory` remains the final record of a runtime that can only
produce one at the end, and takes precedence over appended events.

`live=True` adds two cursor reads to `TRAJECTORY_V1.get`, both framework-owned:

| Request | Reads |
| --- | --- |
| `{task_id, after, limit?}` | one task's events |
| `{context_id, after, limit?}` | the events of every task in a context, in execution order |

Both answer `{context_id, task_id, state, format, events, next, has_more}`
(`TrajectoryEventsResponse`):

- `events` are the events from position `after`, zero-based. `next` is
  `after` plus the number returned, the position to read from next; `has_more`
  says more events are already readable past this page. A page holds at most
  `limit` events (1 to 1,000, default 1,000) and about 4 MiB, but always at
  least one event when one exists. A `limit` outside 1 to 1,000, or `after` past
  the last event, is HTTP 400.
- `state` is `pending` before the first event, `running` while the task runs,
  then `completed`, `failed` or `canceled`. A terminal state is reported only
  once the log can no longer change, so a reader that has reached `has_more:
  false` in a terminal state has every event. The terminal state is recorded
  before the task's terminal A2A status, so the completed-task reads succeed as
  soon as a client sees the task end.
- A context read reports the context's current task, the running one or else the
  latest, and the most recent `format` any of its tasks set; its `state` is
  `running` while any task runs.
- A task or context the agent has not seen, or no longer keeps, is HTTP 404. A
  task is known from the moment `message/send` returns its id, so a 404 for an
  id that was readable means it was evicted, and any cursor held for it, or for
  its context, is no longer valid.

`live=True` also enables the context reads `{context_id}` and
`{context_id, objects}`; the framework answers them with the context's events
unless the agent binds its own handlers, which take precedence. An agent that
overrides the whole `get` operation must accept the cursor requests too.
Clients detect live support from the card, with
`card_request_accepts(get_request, {"task_id", "after"})`.

The logs are kept in memory for up to 1,024 contexts. Past that, whole contexts
are dropped, least recently used first; a context with a task still pending or
running is never dropped, nor is the one whose task has just ended. A running
task's log is logged as a warning once it passes 100 MiB.

#### Trajectory formats

`native` declares the format of the agent's native trajectory:

```python
enable(TRAJECTORY_V1, live=True, native="my-cli-events/1")
```

The card then lists three fields in the trajectory extension's `params`, beside
`methods`:

- `formats`: the formats a read may name.
- `native`: the native trajectory's format, which never changes.
- `default`: the format a read that names none gets; for now it is `native`.

A card without `formats` predates them, so send its reads no `format`. With
`native` declared, the log starts in that format and `set_format` is optional.
A `set_format` or a returned `native_trajectory` in another format fails the
turn as an `agent_error` with code `framework.trajectory_format_mismatch`, whose
message names both formats.

Every trajectory read takes an optional `format`. A read naming none gets the
default. A read naming a format the card doesn't list is HTTP 400 with the error
code `format_not_offered`, and its message lists the formats the card offers.
That check comes before any handler runs, the agent's own included.

Every read the framework answers names the format it served: `{trajectory, format}`,
`{objects, format}`, and the cursor reads' `format`. A task whose result carries a
`native_trajectory` is served in that trajectory's `format`. A context read names
the most recent format its tasks set. Readers trust a response's `format` over
the card. An agent that binds its own context reads should name, in their
responses, the format it serves.

#### Serving ATIF (`atif/1`)

`atif` names the agent's ATIF adapter, an `@atif_adapter` class from
`agentenv_protocol.atif` that reads the `native` format:

```python
enable(TRAJECTORY_V1, live=True, native="my-cli-events/1", atif=MyCliAtif)
```

The card then lists `atif/1` in `formats` too; `default` stays `native`.

The agent builds `atif/1` only when prescribed: a run that reads its copies
says so first with the trajectory extension's `prescribe`
(`POST /ext/trajectory/prescribe`, `{formats: ["atif/1"]}`, each a format the
card offers; it answers every format the agent now builds, native first).

- A prescription holds for each A2A context started after it. A context keeps the
  formats it started with, so no copy misses its first turns, and a later call
  sets them for the contexts after it.
- It's one setting for the whole agent. An agent that serves several runs builds,
  for each new context, what the last call prescribed, whichever run made it.
- With no call the agent builds native only: no ATIF document, no media spool,
  and no turn count of its own. A snapshot restored into it still records the
  count the snapshot carries, so a context prescribed `atif/1` later numbers its
  turns on from there.
- An `atif/1` read of a context that wasn't prescribed it is refused with `409
  format_not_prescribed`. A read that names no format always gets native.

For a context prescribed `atif/1`, the SDK keeps one ATIF document, run through
one adapter instance, and feeds it every event the agent appends, as it appends it. A native
trajectory returned at task end runs through the adapter then. The agent's own
code feeds the adapter's aux files, records that aren't in the native log such
as a hook's notes, with `request.trajectory.aux(name, record)`, where they
happened among the events. `request.trajectory.builds_atif` says whether the task
feeds a copy, so an agent gathers what only its aux files take, such as a log it
tails, only then. An agent with an adapter that both appends events and
returns a native trajectory fails the turn with code
`framework.trajectory_appended_and_returned`, since its ATIF copy would come
from one of them and its native record from the other.

The SDK writes each task's user step from the inbound message and its final
response from the result, both as [PROFILE.md](src/agentenv_protocol/atif/PROFILE.md)
says, stamped on the clock the agent's programs read: the universe's when the
agent follows the env's clock, though the server itself stays on real time. `session_id` is the A2A context id, and `trajectory_id` names the document.
Reads naming `atif/1` are served by the SDK, context reads an agent binds
included:

- A task read returns the context's document as it stood when the task ended,
  with `aux`, the task's aux log (each record with `after`, the number of events
  before it), and `turn_context`, its TurnContext and how it ended: an
  `AuxEntry` each and a `ServedTurn`, both in `agentenv_protocol.atif`. With
  those and the native events, `RecordedTask.from_served` and `replay` rebuild
  the document offline. In the objects form, `aux` and `turn_context` are optional
  grants beside `trajectory`, uploaded only when given; other reads refuse them.
- A context read returns the live page: every step that has closed and whose
  calls are all answered, up to the first that isn't.
- A cursor read pages those closed steps by `step_id`: `after` is the last
  `step_id` read, and `next` is the last one served. Each page carries `header`,
  the document's root without its steps (with `final_metrics` once no task is
  open), and `subagents`, the embedded
  sub-agent trajectories of the tasks its steps belong to, as far as each is
  served. A sub-agent can gain steps while its task runs, so keep each one's
  latest copy; the page that serves a task's last step, which closes only as the
  task ends, carries them whole.
- A task's cursor read may also say what the reader holds, and get only what it
  lacks:
  - `header_digest` is the digest of the header it holds (`""` for none). The
    answer names the header's `header_digest` and leaves `header` out while the
    two match.
  - `subagent_cursors` maps each sub-agent's `trajectory_id` to
    `{after, header_digest}`, the last `step_id` the reader holds of it and its
    header's digest (`{}` at first). The answer then carries each of the task's
    sub-agents by its closed steps past its cursor, whether or not the step that
    started it has closed, and its header, the trajectory without `steps`, only
    when that changed. A sub-agent with neither is left out, and
    `subagent_header_digests` names each one's header digest.

  The card lists both fields on the task cursor read. Detect them with
  `card_request_accepts(get_request, {"task_id", "after", "format",
  "header_digest", "subagent_cursors"})`, and send them only to a card that
  takes them. A read naming neither gets the page above.

Every `atif/1` answer names `schema_version` and `profile_version` beside
`format`. An adapter that raises stops its context's copy, never the turn: the
copy's reads then answer HTTP 409 with code `atif_unavailable`, quoting the
adapter's error with the SDK's secrets left out (below), and native reads are
unaffected.

Each task's user step carries its turn index, the number of tasks its context
started before it. The SDK keeps each context's count on disk, under
`agentenv/turns/` in the user's state folder (`$XDG_STATE_HOME`, else
`~/.local/state`), so a restarted server, or a context it dropped
from memory, goes on counting in a new document of the same session; a home it
can't write keeps the counts in memory, with one warning. A snapshot carries the
count in its `state` object, a JSON object that is the SDK's own: on save the
SDK uploads it after the agent's handler returns and adds it to the answer, and
on load it reads it before the agent's handler runs and seeds the context the
handler restored into, whose next task goes on from the snapshot's count in a
new document. While such a save or load is in flight, a task of its context
waits to start until the agent's handler returns, so the count is the
conversation's the agent captured; a task already running goes on, as a capture
mid-task expects. The agent's handlers leave `state` alone. The card's snapshot
extension names the state the SDK keeps (`"state": ["turns"]` in its params,
`SNAPSHOT_STATE_PARAM`), and agent-env grants the object only to an agent whose
card has it, since an SDK from before it refuses the object.

Every `atif/1` read leaves out the secrets the SDK knows, each written
`[redacted:<length>]` wherever it occurs: in the document, the aux log and the
turn context, inline, uploaded and in cursor pages, whose byte budget counts
what they serve. The SDK knows:

- its control token, and the model credentials in its environment:
  `LITELLM_API_KEY` and the values of `LITELLM_EXTRA_HEADERS`;
- write-only agent-config values: a string whole, and in a mapping what a
  credential-like key names (`Authorization`, `api_key`, `token`, `password`,
  ...), so a mapping of sampling parameters keeps its ordinary words;
- an MCP registration's header values and credential-like query values, and a
  CDP endpoint's header values and the token in its URLs;
- every transfer grant an extension call hands the agent: the parts of its URL
  that carry the credential (a presigned URL's credential-like query values,
  `X-Amz-Signature` but not `X-Amz-Algorithm`, decoded and as the URL writes
  them; else a token-like path segment; a password), its headers other than `Content-Type` and the
  like, and a signed upload form's signing fields. Every copy of the URL holds
  those parts, so a URL an agent prints keeps its host and path and loses its
  signature;
- a clock follower's read token;
- whatever the agent registers with `self.register_secret(value)`, once its app
  exists (in `run`, say).

They're taken from each extension call before any handler runs, the agent's own
included. A value under 8 characters isn't scrubbed, with a warning naming where
it came from. Each is matched raw, JSON-escaped and percent-encoded, the longest
first, and a read scrubs as it serves, so a secret learned after a step was
written is left out too. Native reads keep every secret byte for byte, so a
replay of the served inputs holds what the served copy redacts.

A copy's media files, `media/<sha256>.<ext>` beside the document, wait on the
agent's disk as the adapter names them, one file per sha256, with a PNG, JPEG,
GIF or WebP image's width and height read from its header. The worker pulls
them at each turn's end with the trajectory extension's `media` call, listed on
the card of an agent that serves `atif/1`: `{context_id, objects: {path: write
grant}}` uploads each file the context holds under its exact-object grant, up
to 8 at a time, checking each upload's bytes against its name. It answers what
it uploaded, the paths it holds no file for (`missing`) and the uploads that
failed (`failed`). Neither stops the rest. A file uploaded leaves the agent's
disk, as do a context's files when it is evicted or restored over, and the
rest when the server stops. A reader takes a part path only as
`media/<sha256>.<ext>` and checks the bytes it reads against that name
(`agentenv_protocol.atif.media_file` and `check_media`).

The same agent converts through its adapter on request, with no model, env or
conversation: the trajectory extension's `convert` (`POST
/ext/trajectory/convert`), listed on its card beside `media`, runs a fresh
adapter instance per call and keeps nothing. It takes one of two bodies:

- `{tasks, trajectory_id}` converts a context's recorded tasks, in order, each
  `{turn, native, aux}`: its `turn_context`, its native events and its `aux` log,
  as the task's final reads serve them. A task that logged no native event has
  no native read (404), so its `native` is `[]`. It answers `{trajectory, media,
  schema_version, profile_version, adapter_version}`: the document `replay`
  builds, scrubbed as a live read is, so the tasks a live read served give back
  the document it served when `trajectory_id` names that document's id (with none,
  the document has none) and the converting agent holds the secrets the serving
  one did, as the same agent does. The native events are raw, so a secret the
  serving agent redacted and the converting one doesn't hold, a fresh agent's say,
  stays in what they carry, and a final answer holding it may add the closing step
  the live run left out. `media` is each file the adapter stored, base64 by
  path; a file the turn context names was stored live and isn't sent again.
- `{document}` converts an ATIF document back through the adapter's `from_atif`.
  It answers `{log, session, adapter_version}`: the native log and, base64 by
  name, the files a session resumes from, or `null`. Being native, like a native
  read it keeps what it was given, unscrubbed. An adapter declared with
  `@atif_adapter(..., session=True)` gives those back, and its card's params say
  `atif_session: true`; the adapter kit checks it does (`kit-session`).

An adapter with no `from_atif` answers HTTP 400 `from_atif_unsupported`, and one
that raises on what it's given answers 422 `conversion_failed`, quoting the
error with the SDK's secrets left out; neither touches the agent's own
conversations. Both bodies and answers are
inline JSON.

`enable(..., description="...")` is reserved for declarations carrying
configuration or metadata. It preserves the agent-specific extension prose
published in the Agent Card. The versioned SDK definition provides a generic
fallback, while the activation can describe runtime-specific behavior without
putting mutable card metadata on `@extension(...)` operation references.
A bare definition in `extensions=` declares support implemented opaquely inside
`run()` or entirely by the framework. Binding a standard or custom operation
with `@extension(...)` automatically activates its extension, so no duplicate
entry in `extensions=` is required.

Configuration keywords are definition-owned rather than hardcoded in
`enable()`. A configurable `ExtensionDefinition` supplies a named keyword-only
`configuration_validator` returning `ExtensionConfiguration` with card
`wire_params`, internal `options`, and optional `features` and request
`variants`. `enable()` only
dispatches to that callable. Definitions without a validator reject
configuration keywords, and third-party definitions use the same public API as
the built-ins.

Extension request parsing and schema validation failures return HTTP 400.
An `AgentEnvError` raised by a handler answers with its `status` and the body
`{"ok": false, "error": {code, message, retryable, applied, hint?}}`, as it does
from an env (see [Errors](#errors)). Other unhandled exceptions raised by an
implementation handler return HTTP 500 with a correlation ID; handlers use
`HTTPException` when they intentionally need another status.

Passing `config=MyAgentConfig` automatically enables `AGENT_CONFIG_V1`; direct
`enable(AGENT_CONFIG_V1, ...)` declarations are rejected. The model's fields become the Agent Card's
supported config fields, its defaults seed every task, and Pydantic validates
each deployment-time update. `request.config` is a detached, frozen
`MyAgentConfig`; its JSON-native nested fields remain mutable and serializable.
Runtime code uses typed attributes such as `request.config.model` rather than
string-keyed lookups. `AgentConfig` supplies the platform-owned `name`,
`description`, `role`, and `timeout_seconds` fields. Agents apply
`request.config.timeout_seconds` to their runtime, model, or subprocess call.
Simple Pydantic field aliases are the corresponding wire names in the Agent
Card and `/ext/agent-config` payloads.
The card publishes the validation schema but omits literal default values;
runtime-derived defaults therefore remain private to the agent process.
For compatibility with the current AgentEnv control plane, `role` is also
projected into the generic `TaskRequest.metadata` mapping. Incoming A2A message
metadata is preserved, and a non-null configured value takes precedence.
Runtime-specific fields must also have defaults, allowing partial updates to be
validated against a complete model.
Readback returns only explicitly set values.
Declare sensitive fields as `WriteOnly[T]`; the generated schema advertises
them as `writeOnly`, readback returns `"***"`, and agent code still receives the
validated value as type `T`. Pass `config_readback=False` to `@a2a_agent(...)`
to omit the GET operation entirely.

```python
from agentenv_protocol.a2a_agent import AgentConfig, WriteOnly


class MyAgentConfig(AgentConfig):
    provider_token: WriteOnly[str | None] = None
```

An agent that can turn its own tools off, such as its shell, file or web tools, takes `builtin_tools`, typed
`BuiltinTools` over a `Literal` of its tools' names, so its card's schema names them. A task selects them on
`deploy_agent`: `{"disable": "*"}` turns them all off, `{"disable": [...]}` the ones named, and `{"only": [...]}` keeps
the ones named; the agent applies `request.config.builtin_tools` to its runtime. The MCP tools AgentEnv gives it are not
its own and stay. A selection for an agent whose config has
no `builtin_tools`, or that names a tool its schema doesn't, is refused before the deploy sends it anything.

```python
from typing import Literal

from agentenv_protocol.a2a_agent import AgentConfig, BuiltinTools


class MyAgentConfig(AgentConfig):
    builtin_tools: BuiltinTools[Literal["shell", "read_file", "web_fetch"]] | None = None
```

An agent whose own tools include web search or fetch also takes `web_tools: bool = True` and maps `false` to turning
those tools off, whatever they are called; the MCP tools AgentEnv gives it stay. A task sets it on `deploy_agent`
without knowing which agent runs. `false` for an agent whose config has no `web_tools` is refused before the deploy
sends it anything. A `network_policy` that restricts egress makes `false` the default for an agent that takes it; an
agent that doesn't keeps its web tools, with a warning. A `builtin_tools` list to turn off that names another agent's
web tools, such as Claude Code's `WebSearch` and `WebFetch`, becomes `web_tools: false` on an agent whose schema
doesn't have them. An agent with no web tools of its own can declare the field and ignore it, so such a task runs
on it too.

```python
class MyAgentConfig(AgentConfig):
    web_tools: bool = True
```

`output_format` is author-owned in v1 rather than a field on the base
`AgentConfig`. An agent that supports structured output must declare the field
on its config subclass, apply it to its model or runtime, and return the value
with `TaskResult.builder().add_structured_output(...)`. When an agent does not
advertise the field, AgentEnv's config negotiation omits it; the task may still
succeed with text-only output, and callers must not assume `structured_output`
will be present.

`request.metadata` exposes generic A2A message metadata. The SDK does not assign
provider-specific attribution semantics to it; an agent may pass the mapping to
downstream clients that accept metadata. The examples forward it unchanged to
their model client rather than declaring provider-specific config fields.

Runtime-owned extension behavior is attached with the single generic
`@extension(...)` decorator. Its argument is a versioned SDK operation
reference, so agent code does not repeat URIs, paths, or wire schemas. The
following decorators activate `SNAPSHOT_V1` and `TRAJECTORY_V1` automatically:

Extension handlers must be async functions and use the request type owned by
their operation. Operations with a body require exactly one argument annotated
with that public Pydantic model; bodyless operations require a zero-argument
handler. The framework validates the handler and request before invocation and
derives the Agent Card's required and optional fields from the same model.
Optional fields are part of the operation contract: every implementation
accepts them, while callers may omit them. Agent-specific capabilities use
explicit features or request variants.

```python
from agentenv_protocol.a2a_agent import (
    ContextObjectTrajectoryRequest,
    ObjectSnapshotLoadRequest,
    ObjectSnapshotSaveRequest,
    SNAPSHOT_V1,
    TRAJECTORY_V1,
    extension,
)


@extension(SNAPSHOT_V1.save)
async def save_snapshot(self, request: ObjectSnapshotSaveRequest):
    ...


@extension(SNAPSHOT_V1.load)
async def load_snapshot(self, request: ObjectSnapshotLoadRequest):
    ...


@extension(TRAJECTORY_V1.get.context_objects)
async def get_live_trajectory(self, request: ContextObjectTrajectoryRequest):
    ...
```

The last handler opts that agent into the optional live-context variant of
`TRAJECTORY_V1.get` that uploads through an object grant;
`TRAJECTORY_V1.get.context` (`ContextTrajectoryRequest`) is its inline
counterpart. Without them, or `enable(TRAJECTORY_V1, live=True)`, the
generated card advertises only the framework-owned completed-task variants:
`{task_id}`, answered inline, and `{task_id, objects}`, answered by upload.
Snapshot `save` and `load` are an atomic core contract, while its optional
changelog handlers are enabled as an atomic feature group. A snapshot's optional
`state` object is the SDK's own, which its handlers leave alone (see
[Serving ATIF](#serving-atif-atif1)).
Each operation has at most one response model. The framework validates a
handler's return value against it before serializing, so a response with a
missing or unknown field is an HTTP 500.

After a successful `SKILL_CONFIG_V1.add` handler call, the framework records
the skill's `name` and `description`, plus `skill_md` for an inline skill, and
includes that record in the detached `TaskRequest.skills` snapshot for later
task executions; a bundle's read grants are not kept. It also owns
`SKILL_CONFIG_V1.list` and projects the installed skill onto the live Agent
Card. Agent implementations only install the skill into their runtime; they do
not implement listing or mutate framework/card state. The SDK contract accepts
inline `skill_md` for simple single-file skills and `BundleSkillRequest` for
multi-file or stored skills. A skill name is one path segment matching
`[A-Za-z0-9][A-Za-z0-9._-]{0,127}`, so a runtime can use it as a directory name.
Identity skills remain discoverable but are not injected into
`TaskRequest.skills`. Duplicate names are rejected before installation.

An agent can narrowly replace an SDK implementation while retaining the SDK's
wire contract:

```python
from agentenv_protocol.a2a_agent import (
    TRIGGERS_V1,
    TriggerDecideRequest,
    TriggerRegisterRequest,
    extension,
)


@extension(TRIGGERS_V1.register)
async def register_triggers(self, request: TriggerRegisterRequest):
    return await self.default_handlers.call(TRIGGERS_V1.register, request)


@extension(TRIGGERS_V1.decide)
async def decide_trigger(self, request: TriggerDecideRequest):
    decision = await self.default_handlers.call(TRIGGERS_V1.decide, request)
    # Augment the SDK decision while preserving register/decide/state storage.
    ...


@extension(TRIGGERS_V1.state)
async def trigger_state(self):
    return await self.default_handlers.call(TRIGGERS_V1.state)
```

Because `TRIGGERS_V1.decide` is SDK-owned, the registry automatically
classifies this handler as an override. Such overrides are logged at startup
and reported by `app.state.agentenv_a2a.registry.conformance()`. The override API
deliberately accepts no operational metadata. Non-standard extensions use
`@custom_extension(...)`; that escape hatch rejects the `urn:agentenv:*`
namespace.

All active SDK-owned operations for an extension form one override group. An
agent must override every operation in that group or none of them, preventing
custom and default handlers from observing different state. Partial overrides
fail during application creation. A complete override can reuse SDK behavior
through `await self.default_handlers.call(OPERATION, request)` and augment the
returned value while retaining the default shared state.

`@custom_extension(...)` is single-operation sugar. A custom URI with multiple
operations must use one shared public `ExtensionDefinition`, with each method
bound through `@extension(DEFINITION.operation)`. Repeating
`@custom_extension(...)` for the same URI creates conflicting definitions.
Shared custom definitions activate from their discovered handlers and produce
one Agent Card extension containing all operations.

Reserved `urn:agentenv:*` URIs must use the canonical SDK definition even when
constructing `ExtensionDefinition` or `OperationReference` directly. Extension
routes are rejected when they collide with `GET /health`, the Agent Card route,
or `POST` on the configured A2A JSON-RPC URL.

Existing v1 extensions keep their frozen unversioned routes. New extension
versions must use distinct resource-local versioned paths (for example
`/ext/mcp-config/v2`), and startup rejects duplicate `(path, HTTP method)`
registrations. Consumers use the endpoint advertised by the selected Agent Card
extension rather than constructing paths.

`MCP_CONFIG_V1.list` returns a name-keyed object, never a bare list:
`{"mcp_servers": {name: {"url": url, "has_headers": bool}}}`. Header values
are not exposed. `MCP_CONFIG_V1.add` requires `url` and advertises `headers` and
`name` as optional request fields: `headers` so authenticated deployments match
discovery, `name` so the caller can choose the server alias the harness prefixes
tools with (agent-env relays the env card's name: the MultiEnv's declared name, else
`env` + 4 random digits, giving e.g. `mcp__env4821__<tool>`); when absent the agent mints
`mcp_<8 hex>`.

`CDP_CONFIG_V1` gives an agent the CDP endpoints it drives itself. `add` takes
`name`, `http_url` (`http` or `https`, for clients that discover through
`/json/version`) and `ws_url` (`ws` or `wss`, for clients that connect
directly), with optional `headers` and `metadata`; adding a name again replaces
it. `GET /ext/cdp-config` returns `{"cdp_endpoints": {name: {"has_headers",
"metadata"}}}`: neither the URLs nor the header values, since either can carry
the endpoint's credential. `DELETE /ext/cdp-config` with `{"name"}` removes one;
removing a name that isn't there is not an error. Every task's
`TaskRequest.cdp_endpoints` holds them in full. `TaskRequest.cdp_endpoint(name=None)`
returns the named endpoint, or the only one, and otherwise fails the task as an
`infra_error` with `cdp.no_endpoint` (none, or none by that name) or
`cdp.ambiguous` (several and no name). It fails the task by raising, so call it
before any handler of your own that catches every exception.

`PEER_AGENTS_V1` lets an agent delegate to the other agents in its task. AgentEnv
sets the routing table with `POST /ext/peer-agents` (`{"peers": [{"name", "url",
"card", "description"}]}`; an empty list clears it, and names must be unique), and
`GET /ext/peer-agents` returns it. An agent that enables the extension without
handlers of its own gets the SDK's: the SDK serves six MCP tools, `peer_list`,
`peer_get_card`, `peer_send_message` (send and wait, for at most 50 s, so a call
answers within the 60 s MCP clients commonly give a request), `peer_start_task`,
`peer_get_task` and `peer_cancel_task`, at `/ext/peer-agents/mcp` on the agent's
own port, and adds them to every task's `request.mcp_servers` as `peer_agents`, so
a harness that connects the task's MCP servers gives its model the tools with no
code of its own. The tools wrap the peers' A2A `message/send`, `tasks/get` and
`tasks/cancel`; they answer loopback callers only, while the application's lifespan
runs, and the name `peer_agents` is reserved from `MCP_CONFIG_V1.add`. An agent that
overrides both operations keeps the table itself and gets no tools.

`ATTRIBUTION_PROBE_V1.probe` lets a caller check that an agent forwards attribution
upstream. Attribution is an open map of string dimensions, like AgentEnv's cost
attribution: the SDK assigns no keys, and each deployment uses whatever dimensions
its model gateway understands. An agent records the dimensions it last sent with a
model request and returns them from a bodyless
`POST /ext/attribution-probe` as an `AttributionProbeResponse`:
`{"last_seen_attribution": {<dimension>: <value>, ...}, "last_seen_at_utc": ...}`.
The SDK does not record attribution itself, because only the agent knows what it sent.
The answer is agent-wide rather than per caller, and like every extension route the
probe carries no access check of its own, so expose an agent only to the control plane
that drives it.

`PROXY_V1` hands an agent's turns to a driver outside its sandbox, and `ProxyAgent`
(`agentenv_protocol.a2a_agent.proxy`) serves it. The proxy has no model: each message it
gets stays an open turn, its task working, until the driver replies, and every action the
driver's model takes runs in the proxy, where the agent would work. The driver's first
`POST /ext/proxy/claim` (`{"token"}`, at least 22 characters) sets the token every later
call carries in its body. A claim with another token gets 409, and any other call with a
wrong one 401. The token is held in memory only, never in the environment a command
inherits. Content travels as parts, `{"kind": "text", "text": ...}`; a message with any
other part fails as `proxy.unsupported_part` before the driver sees it. The other
operations:

- `next` (`{"token", "after"}`) waits up to 25 s for the turns' version to pass `after`,
  then returns `{"version", "turns": [{"task_id", "context_id", "parts", "system_prompt",
  "skills"}]}`. A turn its sender cancels drops out of the list.
- `tools` (`{"token", "task_id"}`) lists what the turn can call, with input schemas: the
  tools of each env server registered through mcp-config, and `bash`. Two servers offering
  one name are refused with 409, and servers that haven't all listed their tools within
  600 s get 502. `record` waits for the same listing.
- `act` (`{"token", "task_id", "action_id", "action"}`) runs one action: `{"kind": "tool",
  "server", "name", "arguments"}` calls an env server through `ToolSession`, with the URL
  and headers registered for it, and `{"kind": "bash", "command"}` runs `bash -c` in the
  proxy's folder, as its user, in a process group of its own. Where there is no `bash`, as
  in a minimal image, it runs `sh -c`, and the `bash` tool's description says so. A command
  is done when its shell exits: what it started in the background keeps running, and output
  that arrives more than a second later is read and dropped. Either takes
  `"timeout_seconds"` (3600 for `bash`, 600 for a tool by default). The driver picks
  `action_id`, unique for the proxy, so a retried `act` returns the action it already
  started. It answers `{"done", "result"}` at once when the action ends within the long-poll;
  `result` (`{"token", "action_id"}`) long-polls one that doesn't, and gets 404 once the
  action's turn has closed. A `bash` result is `{"exit_code", "stdout", "stderr",
  "timed_out"}`, with no `exit_code` when the command was stopped and 126 when it couldn't
  start; a tool's is `{"content", "is_error"}`.
- `record` (`{"token", "task_id", "message", "model", "usage"}`) records one model call: an
  OpenAI chat message, an Anthropic message or a string; anything else gets 400. A thinking
  block keeps its signature and a redacted one its data, byte for byte, as a replay sends them
  back; an OpenAI message's `thinking_blocks`, as LiteLLM gives them, are taken over its
  `reasoning_content`. A call the message gives no id gets one, `call_<16 hex>`. Once a turn
  records a call, each action must be one the last recorded call made, by name and
  arguments (a `bash` call by its command alone, a whole float equal to its int), and all of
  them must run before the next `record` or the `reply`, else 409. Each action is recorded as
  the result of the call it matched, the first of two alike going to the first to run.
  Calls to tools the turn doesn't offer aren't checked. `usage` is the call's: a `Usage` the
  driver reports under `REPORTED_USAGE_KEY` (`{"agentenv_usage": usage.to_dict()}`), taken as
  given, or else the model response's own, read by `Usage.from_model_response`. It rides in
  `usage` rather than a field of its own, so a proxy on an earlier protocol still takes the
  record. A reported `Usage` that isn't one gets 400 and leaves the turn as it was. The call's
  input is made to count the cache, its `chat` span shows that reading, and its turn sums it.
  The turn's `Usage`, on its reply or its error, sums each count over the calls that gave it,
  `cost_usd` included. Its `provider_details` give `model_calls`, how many were recorded;
  `unreported`, how many left out each count only some gave, so such a sum reads as a lower
  bound; `cache_unsettled`, how many had cache counts with no word on whether their input held
  them, which leaves the turn's flag unknown; `unrecognized`, how many usages were in no shape
  the reader knows; and each provider's cache-write split, summed.
- `reply` (`{"token", "task_id", "parts"}`, or `"error"` in place of `"parts"`) ends the
  turn: parts complete the task, and an error fails it as `proxy.driver_error`.

A turn's actions belong to it: when it closes, by reply or withdrawal, those still running
are stopped, their whole process groups killed, and its results forgotten; the app's
lifespan stops what runs when it shuts down. The proxy writes the turn's trajectory as it
goes, readable live, as OTel GenAI spans in format `agentenv-proxy/v1`: `chat` for each
recorded call, with the call's whole `Usage` as `agentenv.usage`; `execute_tool` for each
action, naming the call it ran as `gen_ai.tool.call.id` (in a turn that records no call, the
action's own id) and its place among the calls the turn's recorded calls made, from 0, as
`agentenv.tool.call.index`, and, when an env tool's result isn't all text, holding it whole as
`agentenv.tool.content`; and `chain` for the turn, each with an
OTel status: `ERROR` for an action that failed, a command that exited nonzero or timed out,
and a turn that ended in an error. Its card offers atif/1 beside them, which `ProxyAtif`
(`agentenv_protocol.a2a_agent.proxy_atif`) writes: a recorded call is a step with its model,
counts and thinking, each block's signature or data in the profile; an action is the result
of its call, an image, audio or an embedded resource's bytes as a media file; and an action no
recorded call made is a step with no model call. Skills it is given are written to
`~/skills/<name>/`, once each, and a turn names each one's folder.
`ProxyAgent(shell=False)` is a proxy for an agent that works in no sandbox: it offers no
`bash` and keeps no skills. It holds the env servers' headers as any agent does, so run it
with no credentials in its environment and expose it only to the control plane that drives
it.

Runnable, self-contained reference agents live in [`examples/`](https://github.com/scaleapi/agentenv-framework/tree/main/packages/agentenv-protocol/examples):
the normal, streaming, and multimodal `run(request)` paths, single- and
multi-operation custom extensions, and advanced ASGI-lifespan plus
common SDK-operation override hooks.

The agent examples make real OpenAI-compatible model calls. Set
`LITELLM_API_KEY` and, when needed, `LITELLM_BASE_URL`; they also send the headers in
`LITELLM_EXTRA_HEADERS`, a JSON object AgentEnv sets when the endpoint needs any. Their typed
agent config selects the model and system prompt for each deployment. Tests inject a fake
model client, so the example suite remains offline and deterministic.

### Object transfer

Skill bundles, trajectories, snapshots and changelog increments move as bytes
through short-lived HTTPS grants that AgentEnv issues from its object store, so
an agent never holds storage credentials or a provider location. The types and
helpers live in `agentenv_protocol.transfers`, which depends only on `pydantic`
and `httpx`; `agentenv_protocol.a2a_agent` re-exports them.

| Type | Wire shape |
| --- | --- |
| `HttpGetGrant`, `HttpPutGrant` | `{kind: "http-get" \| "http-put", url, expires_at, headers?}`, one exact object |
| `HttpPartsPutGrant` | `{kind: "http-put-parts", part_bytes, urls, expires_at, headers?}`, one exact object in consecutive parts |
| `HttpPostPolicyGrant` | `{kind: "http-post-policy", url, fields, path_field, file_field, headers?}`, multipart POST |
| `WriteNamespaceGrant` | `{root_path, expires_at, max_objects, max_object_bytes, max_total_bytes, write: HttpPostPolicyGrant}` |
| `ReadObject` | `{media_type, max_bytes, size_bytes?, sha256?, read: HttpGetGrant}` |
| `WriteObject` | `{media_type, max_bytes, write: HttpPutGrant \| HttpPartsPutGrant}` |
| `Uploaded` | `{size_bytes, sha256?}` |

URLs are absolute HTTPS and timestamps are UTC. `size_bytes` and `sha256`
describe the stored bytes. Through a parts grant, part `k` (from 1) is bytes
`[(k-1)*part_bytes, min(k*part_bytes, size))`, PUT to `urls[k-1]` with exact
`Content-Length` and the grant's `headers` as given; every part but the last is
exactly `part_bytes`, and `max_bytes` is at most `part_bytes` times the number of
URLs. `agentenv_protocol.transfers.part_ranges(size_bytes, part_bytes)` gives each
part's offset and length, for issuers and receivers alike. `upload()` sends `PARTS_IN_FLIGHT` parts at once and retries each on its own;
the object exists once the issuer completes it, and only a one-part upload reports
`sha256`. The extensions use them as follows (`?` marks an
optional field, `|` an alternative request):

| Operation | Request | Response |
| --- | --- | --- |
| skill `add` | `{name, description, skill_md}` \| `{name, description, skill_bundle: {max_total_bytes, files: [{path, object: ReadObject}]}}` | `{name}` |
| trajectory `get` | `{task_id, format?}` \| `{context_id, format?}` | `{trajectory, format}` |
| | `{task_id \| context_id, objects: {trajectory: WriteObject}, format?}` | `{objects: {trajectory: Uploaded}, format}` |
| | `{task_id \| context_id, after, limit?, format?}` | `{context_id, task_id, state, format, events, next, has_more}` |
| snapshot `save` | `{context_id, objects: {trajectory: WriteObject, workspace?: WriteObject}}` | `{context_id, objects: {trajectory: Uploaded, workspace?: Uploaded}}` |
| snapshot `load` | `{objects: {trajectory: ReadObject, workspace?: ReadObject}, target_context_id?}` | `{context_id}` |
| `enable-changelog` | `{write_namespace: WriteNamespaceGrant, roots?}` | `{roots}` |
| `apply-changelog` | `{increments: [{sequence, object: ReadObject}], resume_conversation?, target_context_id?}` | `{count, context_id?}` |

A bundle contains a root `SKILL.md`; its paths are unique, normalized and
relative, and their `max_bytes` sum to at most `max_total_bytes`. An uploaded
trajectory is the JSON encoding of the trajectory value. Snapshot objects are
opaque `application/octet-stream` in the runtime's own format; when AgentEnv
sends a workspace grant, the agent uploads the workspace. A changelog agent
names each increment under the namespace root by its absolute zero-based
tool-call position, six digits plus an optional extension (`000042.tar`);
positions are unique but may be sparse, and apply receives them in increasing
`sequence` order, or none when a rewind stops before the first tool call.
AgentEnv ignores response fields it does not know, so a response may carry more
than these shapes; the SDK still refuses unknown request fields.

`upload(target, source)` and `download(source, destination)` move one object;
`NamespaceUploader(grant).upload(relative_path, source)` writes under a
namespace. An upload's source is a file path or bytes already in memory. Use one uploader per grant: it runs uploads one at a time, counts an
overwrite once and enforces the grant's limits. The helpers stream within the
limits, refuse expired grants and redirects, download with identity encoding and
check the raw bytes' size and hash, and retry `transfer_unavailable` and
`transfer_timeout` up to three attempts while the grant is unexpired. A
`TransferError` raised by a handler is returned with the status below and the
body `{"error": {"code", "message", "retryable"}}`; the message never carries
grant material, provider response bodies or local paths.

| Code | HTTP | Retryable with the same grant |
| --- | ---: | --- |
| `invalid_transfer` | 400 | No |
| `grant_expired` | 410 | No |
| `transfer_too_large` | 413 | No |
| `integrity_mismatch` | 422 | No |
| `transfer_rejected` | 502 | No |
| `transfer_unavailable` | 502 | Yes |
| `transfer_timeout` | 504 | While unexpired |

Grants are secrets: agents must not log, store or echo them, and the helpers
keep grant URLs out of `httpx` logs. A provider signature authorizes storage
access but does not prove that AgentEnv chose the URL, so endpoint and egress
controls remain the trust boundary. The limits are enforced by the helpers,
that is by the uploading agent. AgentEnv accepts a trajectory upload response
without reading the object back, and registers a snapshot only once both its
objects are in the store.

SDK agents advertise only these shapes, and AgentEnv sends no others. It moves
a skill bundle, snapshot or changelog only through grants, so the call needs an
agent that advertises the object variant and an object store that issues grants
(the S3, Cloud Storage and local stores do, though S3 issues the namespace grants
changelog capture needs only when it signs with long-term credentials); otherwise
it fails before anything is sent.
Skills given as SKILL.md text and trajectories returned inline need no grants.
A snapshot is restored only from the snapshot objects in the table above; one
that holds the runtime's own files instead cannot be. An
agent-env release without the object variants sends other shapes, which SDK
agents refuse apart from inline skills and trajectories, and cannot load
portable snapshots or changelogs, so do not run one alongside these agents.

#### Staging

When the object store's grants cannot reach the agent, as with a local store
and an agent on a remote sandbox, AgentEnv moves the objects through the agent
itself. Every SDK agent serves the staging extension, `urn:agentenv:staging/v1`,
a small object store at `/ext/staging` on its own server. Before a call
AgentEnv pushes what the agent will read into it; after the call it pulls what
the agent wrote. The grants it sends are the ordinary ones above, with URLs
naming staged paths on the agent's own URL, so handlers are unchanged.

A sandbox can't always call its own public URL, so each of those grants also
carries an `AgentEnv-Staging-Path` header: the path the agent's own server
serves the URL at, such as `/ext/staging/{path}`. The helpers send such a
request to that server over loopback, `http://127.0.0.1:{port}/ext/staging/{path}`,
and to the grant's URL only when nothing listens there. The port is the one the
SDK's server took the request being served on, or else `A2A_PORT` (set by AgentEnv
on agents it deploys from an image), as in a separate process such as a hook.
An agent with transfer code of its own gets the same URL from
`transfers.loopback_url(url, headers)`, and an agent with a server of its own
marks each request with `transfers.serving_on(port)`.

| Route | Does |
| --- | --- |
| `PUT /ext/staging/{path}` | stores the body |
| `GET /ext/staging/{path}` | returns it, with an `ETag` |
| `POST /ext/staging/{prefix}` | stores a multipart upload's `file` at `{prefix}/{key}`, `key` being a form field sent before it |
| `GET /ext/staging/{prefix}/` | lists `{objects: [{path, size_bytes, etag}]}` below the prefix |
| `DELETE /ext/staging/{path}` | removes the object, only while it still matches an `If-Match` tag when one is given |
| `DELETE /ext/staging/{prefix}/` | removes everything below the prefix |

A path's first segment is an id AgentEnv generates, at least 22 characters, and
never shares, which is what keeps staged objects private on a public agent URL.
Everything staged counts against `AGENTENV_STAGING_MAX_BYTES` (16 GiB unless
set; `0` turns staging off) and lives until AgentEnv removes it or the server
process ends, in a directory of the process's own (or under
`AGENTENV_STAGING_DIR` when set) that only the server's user can read. One
server process owns a staging directory. An agent that doesn't use the SDK can serve the same routes
and add `{uri: "urn:agentenv:staging/v1", params: {endpoint: "/ext/staging"}}`
to its card.
