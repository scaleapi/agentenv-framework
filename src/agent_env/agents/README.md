Agents that come with agent-env, each an agent folder a bundle builds and deploys like its own.

`agents/claude-code/` runs Anthropic's [Claude Code](https://code.claude.com/docs/en/headless) CLI behind an A2A
server: the prompt goes to `claude -p`, the task env's MCP servers to `--mcp-config`, and its stream-json output is the
turn's trajectory. It's the default agent, so a `deploy_agent` or an agent judge that names no agent deploys it. Name it
from another bundle as `claude-code`, the alias `aliases.toml` gives it, or by its id,
`@local/agentenv-framework/agents/claude-code`; an agent of your own with the id `claude-code`, in your bundle or your
store, is the one `claude-code` names instead. `agent-env a2a-agent list` lists the agents a task can name, with
their aliases, and `agent-env run <bundle> --agent pi` runs a bundle's solver as another of them for one run, its
tasks left as written.

It needs Docker, and a model endpoint serving Anthropic's Messages API, `<base>/v1/messages`, which a LiteLLM gateway
does: the `[model]` base URL and key reach it as `ANTHROPIC_BASE_URL` and a bearer token, and `[model.headers]` are sent
on every model call, with the run's `project_id` and `task_id` as `x-litellm-customer-id` and `x-litellm-tags` (the
run's tags join an `x-litellm-tags` that `[model.headers]` names, whose own keys, such as `taskId`, win). The
`LITELLM_*` variables stay in its environment too, so a script the model runs can call the endpoint. The image holds
Claude Code, which is Anthropic's software under its
[Commercial Terms](https://www.anthropic.com/legal/commercial-terms); a release also publishes the image, CLI included,
at `ghcr.io/scaleapi/agentenv-claude-code:src-<hex>`, built from this folder, and again only when
the folder changes. A run that deploys the agent registers that image when it's published for the sources installed: each deploy
pulls it by its digest and builds it from this folder only when it can't, and a provider that runs images by name can
run it. The CLI's version is the Dockerfile's
`CLAUDE_CODE_VERSION`. The image gives the scripts the model runs
`node`, without npm or npx; `jq`, which the CLI tells the model to query an MCP result with when the result is over its
token cap and saved to a file; and the Python packages `model-requirements.txt` pins: boto3, and openpyxl, pypdf,
python-docx and python-pptx, which read the .xlsx, .pdf, .docx and .pptx files tasks often give the model. Without them
a script that opens such a file stops at `ModuleNotFoundError`, and the model spends turns working around it or fails
the task for a reason that isn't the model's; a sandbox with no network can't install them either. They add about 50 MB,
mostly the lxml and Pillow they depend on, and their pins match the Codex and Gemini images' and Harbor bundles', so a
task's documents read the same way in each. A `deploy_agent` `builtin_tools`
selection picks the CLI's own tools: `{"disable": "*"}` and `{"only": [...]}` become its `--tools` list, a list to
turn off becomes `--disallowedTools`, which keeps the CLI's defaults for the rest, and any selection adds
`--strict-mcp-config`, so its MCP servers are only the task env's. A `deploy_agent` `peer_tools: false` also leaves out the peer_agents MCP
server, so the agent can't message the task's other agents; an agent whose agent-config takes no `peer_tools` fails
the deploy. A `deploy_agent` `web_tools: false` adds `WebSearch` and `WebFetch` to `--disallowedTools`, whatever
`builtin_tools` selects. A `deploy_agent` `egress_proxy` (`sandbox_name` and `port` of a `deploy_sandbox` step that
serves an explicit HTTP proxy, optionally `container_name` and `ca_cert_path`) sends the agent's web traffic through
that proxy: the step needs an allowlist `network_policy`, adds the proxy's exact tunnel host to it, and sets the
`HTTP(S)_PROXY` and `ALL_PROXY` variables, which the CLI and the commands it runs read. `NO_PROXY` keeps loopback,
the model endpoint, the envs it is registered with and any host the step's own `NO_PROXY` names direct; other
allowlisted hosts stay on the proxy, since `NO_PROXY` also matches their subdomains. A step that sets its own proxy
variables is refused. As
under any restricting policy, the agent's own web tools are off unless the step sets `web_tools: true`, which also
turns on hosted search, a path that doesn't go through the proxy. The proxy must take forward requests and `CONNECT`
through the provider's tunnel, which is up to the provider. With `ca_cert_path`, for a proxy that intercepts TLS, the step reads that one public
certificate from the proxy's sandbox, refuses anything but a single CA certificate with no key, appends it to the
agent's `/etc/agentenv/ca.pem` and `ca-bundle.pem` before the agent's first prompt, and records its SHA-256 on the
deployed agent; nothing is stored. While an agent clock is armed the image's own clock proxy takes the CLI's proxy
variables, so an agent behind `egress_proxy` should not be armed. `egress_proxy` can't be combined with the step's
`sandbox_name`: a restricting policy can't be applied to an existing sandbox, so the deploy is refused. `NO_PROXY` is
fixed at deploy, so a host the agent learns later (another agent's URL, an env outside `env_ids`) goes through the
proxy. Only the antigravity, claude-code, codex, grok-build, letta-code, muse-code, opencode and prime-agent images ship those two
files and point `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and `NODE_EXTRA_CA_CERTS` at them. On any other image
`ca_cert_path` fails: the step closes the agent and raises `egress_proxy could not add the proxy's CA to the agent's
trust files: no /etc/agentenv/ca.pem`. A client that ignores those variables rejects an intercepting proxy. The CA is
appended as root in the agent's container on a VM, and as the provider's exec user otherwise; the step fails if any
append fails. Tool search is off unless the agent's environment sets
`ENABLE_TOOL_SEARCH`, so the CLI sends the env's tools and its own up front. The names are `ClaudeCodeTool`'s in
`claude_bridge.py`: every tool the pinned CLI has, though which it offers by default depends on the model. A test fails
when the Dockerfile's `CLAUDE_CODE_VERSION` moves, until `ClaudeCodeTool` and `TOOLS_CLI_VERSION` move with it.

The image can follow a task env's clock the way a computer does. It runs the computer base's clock follower and egress
proxy, taken from `utils/faketime_clock` and `utils/egress_proxy` through its `shared_sources.toml`, each as its own
user under root's supervisord (`start-agent`, `root.conf`), with agent-env's libfaketime preloaded for the agent's user.
The A2A server starts with the real-time marker, so it and its records stay on real time, and serves clock/v1's
`sync_time`, which the protocol's framework serves on the card of any agent in an image with the follower
(`agentenv_protocol.a2a_agent.clock`).

- **Off by default.** Without `agent_clock` on `sync_env_clock`, the agent keeps real time, as its files' modification
  times do, and reads the env's time only from the gateway's `get_time`. A CLI that judges a file's age by those times,
  as Claude Code's transcript cleanup does, would otherwise take a fresh file for one as old as the env's date is ahead.
- **Opted in.** Once a `sync_env_clock` with `agent_clock` (`require_agent_clock` implies it) has armed the clock, it
  declares the agent at the gateway as a follower with a read token of its own and calls its `sync_time` with the
  follower's config, which the server writes; `deploy_agent` does the same for an agent it deploys while that clock is
  armed. From then on the CLI, its own "Today's date is" line included, and every command the model runs read the env's
  time, and a clock write that waits for followers waits for the agent. A resumed Claude Code session keeps its first
  turn's date line as history; when the date has changed by its next model call, between turns or during one, the CLI
  adds "The date has changed. Today's date is now ..." (`tst/integration/agent/claude_code_date_test.py` checks the
  pinned CLI does).
- **OpenCode's CLI on real time.** OpenCode orders a session's messages by when they were written and takes no time
  before 1970, so on the env's clock a clock set behind its messages broke the session. Where the image follows the
  clock, the bridge starts the CLI on real time; the commands it runs still read the env's time. While the clock is
  armed, the turn's model relay puts the env's date, read from `date`, in the prompt's "Today's date" line and the
  websearch tool's year, and the CLI enables no provider but the endpoint, so no call bypasses the relay. A call whose
  date the relay can't read or place is refused, so the turn fails rather than tell the model the machine's date
  (`opencode_date.py`).
- **Antigravity's harness on real time.** The Antigravity SDK's harness is a static Go binary, which libfaketime can't
  reach, so it keeps real time while the commands it runs read the env's. While the clock is armed, the turn's model
  relay puts the env's time, read from `date`, in the "The current local time is" line the harness opens each user
  message with, and keeps the time each turn was given, so a resumed conversation's history doesn't change
  (`antigravity_date.py`). A call whose time it can't read is refused.
- **For the rest of the run.** An agent that follows goes on following: a later `sync_env_clock` without `agent_clock`
  re-arms the clock it follows, and only agents that never followed keep real time.
- **Through the egress proxy.** While the agent follows an armed clock, the CLI goes out through the egress proxy, which
  keeps TLS working at any date the clock shows, a live site's, an env MCP server's or the model endpoint's. Only
  loopback hosts (the peer-agents MCP server's), `host.docker.internal`, the hosts the agent's `NO_PROXY` names and the
  hosts it reaches by plain HTTP alone, which have no certificate to check, go direct. `NO_PROXY` goes by host, not
  scheme, so a host the agent also reaches over TLS stays behind the proxy. The image's proxy reaches private networks
  too (`AGENTENV_EGRESS_PRIVATE`), so a host over TLS at a private address works at any date as well. Unarmed, the page
  holds real time and the CLI goes out directly. Which way it goes is settled when the bridge starts the CLI, so a clock
  armed while a CLI runs reaches its proxy settings with the next one: arm the clock before the turn that needs it.
- **One rule for every clocked agent.** That rule is `agent_egress.py` in `utils/agent_clock`, which only agent images
  take (`agent_clock = "utils/agent_clock"` in `shared_sources.toml`), so changing it rebuilds no computer base. The
  bridge imports it, and the image and `install.sh` copy it beside the bridge with the clock's `clockpage.py`, whose
  layout and check it reads the page by, so every agent put on the clock, OpenCode's, Letta Code's, Antigravity's,
  Codex's, Grok Build's, Muse Code's and Prime Agent's too, goes out the same way.
- **Codex's CLI on real time.** The Codex CLI is a static binary, which the preloaded library never reaches, so it
  keeps real time whatever the clock; the commands it runs read the env's time. While the clock is armed, each CLI
  run's model relay puts the env's date, read from `date`, where the CLI writes its own, and refuses a call it can't date
  (`codex_date.py`).
- **Grok Build's CLI on real time.** The Grok Build CLI is a static binary as well, so it keeps real time whatever the
  clock, while the commands it runs read the env's time. While the clock is armed, each CLI run's model relay puts the
  env's date, read from `date`, where the CLI writes its own, and refuses a call it can't date (`grok_date.py`).
- **Muse Code's CLI on real time.** The Muse Code CLI is a static binary too, so it keeps real time whatever the clock,
  while the commands it runs read the env's time. While the clock is armed, each CLI run's model relay puts the env's
  date, read from `date`, where the CLI writes its own, and refuses a call it can't date (`muse_date.py`).
- **Prime Agent's CLI on the env's clock.** The Prime Agent CLI is a glibc binary and its Python kernel a glibc build,
  so the preloaded libfaketime reaches both: the date its system prompt gives the model, its session logs and every
  command the model runs read the env's time, and no relay rewrite is needed.

Started as a user other than root, the image runs the A2A server alone, on real time, as before.

`install_agent` installs it too, into a container a task already runs or onto a `vm` sandbox's Linux host, with
`install.sh` from its folder: Claude Code's native build for the target's CPU and libc, uv, and the agent's requirements
in a Python of its own, so the target's Python is left alone. The CLI runs its commands in bash or zsh, so a target with
neither, Alpine's for one, gets bash from its own package manager. The agent works in the container's working directory,
or in `/app` on the host.

`agents/pi/` runs the [pi coding agent](https://github.com/earendil-works/pi/tree/main/packages/coding-agent) behind
the protocol's A2A agent framework: each turn is one `pi --mode json` run, the task env's MCP servers go to its
`mcp.json`, and its JSON events are the turn's trajectory. Name it as `pi`, its alias, or by its id,
`@local/agentenv-framework/agents/pi`. It calls
the `[model]` endpoint as an OpenAI-compatible one and takes its model from the prompt, so its smoke task needs
`[model] default` (or the `agent` role) set. It declares `install/v1` too, for Debian or Ubuntu targets.
Its folder's `README.md` covers the extensions it implements.

`agents/codex/` runs OpenAI's [Codex CLI](https://github.com/openai/codex) behind the protocol's A2A agent framework:
each turn is one `codex exec --json` run, resumed in the context's Codex thread, the task env's MCP servers go to its
`config.toml` through `mcp-remote`, and its JSON events are the turn's trajectory. Name it as `codex`, its alias, or by
its id, `@local/agentenv-framework/agents/codex`. It calls the `[model]` endpoint's OpenAI-compatible Responses API,
`<base>/openai/v1/responses`, which a LiteLLM gateway serves, and takes its model from the prompt, so its smoke task
needs `[model] default` (or the `agent` role) set. It declares `install/v1` too, into a container or onto a `vm`
sandbox's Linux host, with glibc. Its folder's `README.md` covers the extensions it implements.

`agents/gemini/` runs Google's [Gemini CLI](https://github.com/google-gemini/gemini-cli) behind the protocol's A2A
agent framework: each turn is one `gemini -p` run, resumed in the context's Gemini session, the task env's MCP servers
go to the run's own settings, and its stream-json events are the turn's trajectory. Name it as `gemini`, its alias, or
by its id, `@local/agentenv-framework/agents/gemini`. It calls the `[model]` endpoint's Gemini passthrough,
`<base>/gemini`, which a LiteLLM gateway serves, through a proxy in the agent that adds the run's attribution; a model
named with a provider prefix, such as `vertex_ai/...`, goes to `<base>/v1/chat/completions` instead. It takes its
model from the prompt, so its smoke task needs `[model] default` (or the `agent` role) set. It declares `install/v1`
too, into a container or onto a `vm` sandbox's Linux host, with glibc. Its folder's `README.md` covers the extensions
it implements.

`agents/opencode/` runs the [OpenCode](https://github.com/anomalyco/opencode) CLI behind the protocol's A2A agent
framework: each turn is one `opencode run --format json` run, resumed in the context's OpenCode session, the task env's
MCP servers go to the run's own inline config, and its JSON events are the turn's trajectory. Name it as `opencode`, its
alias, or by its id, `@local/agentenv-framework/agents/opencode`. It calls the `[model]` endpoint as an
OpenAI-compatible one, `<base>/v1/chat/completions`, and takes its model from the prompt, else
`anthropic/claude-sonnet-5-5`. It declares `install/v1` too, into a container or onto a `vm` sandbox's Linux host,
with glibc. Its folder's `README.md` covers the extensions it implements.

`agents/grok-build/` runs xAI's [Grok Build](https://docs.x.ai/build/overview) CLI behind the protocol's A2A agent
framework: each turn is one `grok --output-format streaming-json` run, resumed in the context's Grok session, the task
env's MCP servers go to the context's own `config.toml`, and its streaming-json events are the turn's trajectory. Name
it as `grok-build`, its alias, or by its id, `@local/agentenv-framework/agents/grok-build`. It calls the `[model]`
endpoint as an OpenAI-compatible one, `<base>/v1`, through a model relay that adds the run's attribution and counts
usage, and takes its model from the prompt, else `xai/grok-4.6`, which runs as the CLI's own `grok-4.6` with only its
routing changed. It declares `install/v1` too, into a container or onto a `vm` sandbox's Linux host, on any libc. Its
folder's `README.md` covers the extensions it implements.

`agents/mistral-vibe/` runs Mistral's [Mistral Vibe](https://github.com/mistralai/mistral-vibe) CLI behind the
protocol's A2A agent framework: each turn is one `vibe -p --output streaming` run, resumed in the context's Vibe
session, the task env's MCP servers go to the context's own `config.toml`, and its streaming events are the turn's
trajectory. Name it as `mistral-vibe`, its alias, or by its id, `@local/agentenv-framework/agents/mistral-vibe`. It
calls the `[model]` endpoint under Vibe's own Mistral backend, `<base>/v1`, through a model relay that adds the run's
attribution and counts usage, and takes its model from the prompt, else `VIBE_A2A_MODEL`. Its folder's `README.md`
covers the extensions it implements.

`agents/muse-code/` runs Meta's [Muse Code](https://dev.meta.ai/docs/muse-code/) CLI behind the protocol's A2A agent
framework: each turn is one `muse exec --json` run, resumed in the context's Muse session, the task env's MCP servers go
to the context's own `settings.json`, and its `exec --json` records are the turn's trajectory. Name it as `muse-code`,
its alias, or by its id, `@local/agentenv-framework/agents/muse-code`. It calls the `[model]` endpoint's
OpenAI-compatible Responses API, `<base>/v1/responses`, and Meta's model catalog at `<base>/muse-code/models`, through a
model relay that adds the run's attribution and counts usage, and takes its model from the prompt, else
`meta_ai/muse-spark-1.3`, which the CLI runs as Meta's own `muse-spark-1.3` with only its routing changed. It declares
`install/v1` too, into a container or onto a `vm` sandbox's Linux host, on any libc. Its image and an install fetch
the pinned CLI from Meta and check its sha256. Its folder's `README.md` covers the extensions it implements.

`agents/prime-agent/` runs Prime Intellect's [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) CLI behind
the protocol's A2A agent framework: each turn is one headless `prime-agent --mode json` run, without its daemon, resumed
in the context's session, each context with an agent dir of its own whose `settings.json` takes the task env's MCP
servers, and its JSON events are the turn's trajectory. Name it as `prime-agent`, its alias, or by its id,
`@local/agentenv-framework/agents/prime-agent`. It calls the `[model]` endpoint as an OpenAI-compatible one,
`<base>/v1/chat/completions`, through a model relay that adds the run's attribution and counts usage, and takes its
model from the prompt, else `PrimeIntellect/INTELLECT-4`, which runs with the CLI's own catalog entry for it. It
declares `install/v1` too, into a container or onto a `vm` sandbox's Linux host, with glibc 2.35 or newer. Its image
and an install fetch the pinned CLI from Prime Intellect's GitHub release and check its sha256. Its folder's
`README.md` covers the extensions it implements.

`agents/antigravity/` runs Google's [Antigravity SDK](https://pypi.org/project/google-antigravity/) behind the
protocol's A2A agent framework, in process rather than a CLI: each turn is one `Agent.chat()` of the SDK, resumed in the
context's SDK conversation, the task env's MCP servers are its streamable-HTTP servers, and its streamed steps, with each
tool call's result from the SDK's hooks, are the turn's trajectory. Name it as `antigravity`, its alias, or by its id,
`@local/agentenv-framework/agents/antigravity`. Its harness calls the `[model]` endpoint as an OpenAI-compatible one,
`<base>/v1/chat/completions`, through a relay that adds the key and the run's attribution and counts usage, and takes
its model from the prompt, else `anthropic/claude-sonnet-5-5`. It declares `install/v1` too, into a container or onto a
`vm` sandbox's Linux host, with glibc. Its folder's `README.md` covers the extensions it implements.

`agents/letta-code/` runs [Letta Code](https://github.com/letta-ai/letta-code) behind the protocol's A2A agent
framework: each turn is one `letta --backend local -p --output-format stream-json` run, resumed in the context's
conversation, with a separate local agent and memory per context. Name it as `letta-code`, its alias, or by its id,
`@local/agentenv-framework/agents/letta-code`. It calls the `[model]` endpoint as an OpenAI-compatible one through
a relay that adds task attribution, and takes its model from the prompt, else `openai/gpt-4.1-mini`. It declares
`install/v1` too, into a container or onto a Linux host with glibc. Its folder's `README.md` covers the extensions
it implements. Run its smoke task with `agent-env run agents --task letta-code-smoke`.

`agents/browser-use/` runs [browser-use](https://github.com/browser-use/browser-use) 1.0 behind the protocol's A2A
agent framework: each turn is one `agent.py` run, in browser-use's own environment, that drives the browser the task
gives it through `cdp-config/v1`, with the task env's MCP tools beside it, and a context's turns continue one
conversation. Name it as `browser-use`, its alias, or by its id, `@local/agentenv-framework/agents/browser-use`. It
takes its model from the prompt and calls the `[model]` endpoint through its Anthropic Messages route for a Claude
model, as browser-use runs Claude, and as an OpenAI-compatible one for any other. Its folder's `README.md` covers the
extensions it implements. Run its smoke task with `agent-env run agents --task browser-use-smoke`.

`agents/openhands/` runs the [OpenHands](https://github.com/OpenHands/software-agent-sdk) agent behind the
protocol's A2A agent framework, driving the OpenHands SDK in process rather than a CLI: each turn is one run of a
persisted SDK conversation, the task env's MCP servers go to its `mcp_config`, and its SDK events are the turn's
trajectory. Name it as `openhands`, its alias, or by its id, `@local/agentenv-framework/agents/openhands`. It
calls the `[model]` endpoint through LiteLLM and takes its model from the prompt, so its smoke task needs
`[model] default` (or the `agent` role) set. It declares `install/v1` too, for Debian or Ubuntu targets. Its folder's
`README.md` covers the extensions it implements.

`agents/pydantic-ai/` runs a [Pydantic AI](https://ai.pydantic.dev) agent with the
[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) `Coder` tools (shell, file tools, sub-agents) behind the
protocol's A2A agent framework, in process rather than a CLI: each turn is one run of the agent continuing the
context's persisted message history, the task env's MCP servers are its toolsets, and its messages are the turn's
trajectory. Name it as `pydantic-ai`, its alias, or by its id, `@local/agentenv-framework/agents/pydantic-ai`. It calls
the `[model]` endpoint as an OpenAI-compatible one, `<base>/chat/completions`, and takes its model from the prompt, so
its smoke task needs `[model] default` (or the `agent` role) set; a `vllm:` prefix, as in `vllm:qwen3.8-27b`, fits its
requests to the model's family as a vLLM server needs. It declares `install/v1` too, for Debian or Ubuntu targets. Its
folder's `README.md` covers the extensions it implements.

`agents/hermes/` runs Nous Research's [Hermes Agent](https://github.com/NousResearch/hermes-agent) behind the
protocol's A2A agent framework: each turn is one `hermes agentenv turn`, a command the agent's own Hermes plugin adds,
which runs the turn in its process, resumed in the context's Hermes session; each context is a Hermes profile of its
own, the task env's MCP servers go to its `config.yaml`, and Hermes' plugin hook events are the turn's trajectory. Name
it as `hermes`, its alias, or by its id, `@local/agentenv-framework/agents/hermes`. It calls the `[model]` endpoint as
an OpenAI-compatible one, `<base>/v1/chat/completions`, and takes its model from the prompt, else
`anthropic/claude-sonnet-4-6`. Its folder's `README.md` covers the extensions it implements.

A release publishes Antigravity's, Codex's, Gemini's, Grok Build's, Muse Code's, Hermes', OpenCode's, pi's, Prime
Agent's, OpenHands' and Pydantic AI's images too, at `ghcr.io/scaleapi/agentenv-antigravity:src-<hex>`,
`ghcr.io/scaleapi/agentenv-codex:src-<hex>`, `ghcr.io/scaleapi/agentenv-gemini:src-<hex>`,
`ghcr.io/scaleapi/agentenv-grok-build:src-<hex>`, `ghcr.io/scaleapi/agentenv-mistral-vibe:src-<hex>`,
`ghcr.io/scaleapi/agentenv-muse-code:src-<hex>`,
`ghcr.io/scaleapi/agentenv-hermes:src-<hex>`, `ghcr.io/scaleapi/agentenv-opencode:src-<hex>`, `ghcr.io/scaleapi/agentenv-pi:src-<hex>`,
`ghcr.io/scaleapi/agentenv-prime-agent:src-<hex>`, `ghcr.io/scaleapi/agentenv-openhands:src-<hex>` and `ghcr.io/scaleapi/agentenv-pydantic-ai:src-<hex>`, each built again only when its folder changes, and a run deploys
them as it does Claude Code's: it pulls the image
published for the sources installed, by its digest, and builds it from the agent's folder only when it can't.

`agents/proxy/` is the Episode API's, not an agent to pick for a task. It serves the protocol's `ProxyAgent`,
which has no model: an episode deploys it in the place of the agent its caller plays, and the caller's model acts
through it over `urn:agentenv:proxy/v1`. Env tool calls and `bash` run in it, where the agent would work, and it
records the turn. Its image works in `/app` as user `agent`. On a `vm` sandbox's host, `install.sh` installs it
where the agent it replaces declares it works (`workdir_host` and `user_host` in that agent's `install/v1`), with
the host's own Python in a venv; into a task's container, it installs as root in the container's working directory,
as an agent installed there works, with a private Python of uv's. Its `agent.toml` sets `takes_credentials = false`, so it's given no model key or
store credentials. A release publishes its image at `ghcr.io/scaleapi/agentenv-proxy:src-<hex>`, as it does the
others'. It has no alias and no smoke task: with nobody driving it, a prompt only waits out its deadline.

`agent-env run agents` runs every agent's smoke task, pulling or building each image; `--task claude-code-smoke` runs
Claude Code's alone, `--task codex-smoke` Codex's, `--task gemini-smoke` Gemini's, `--task grok-build-smoke` Grok Build's, `--task mistral-vibe-smoke` Mistral Vibe's, `--task muse-code-smoke` Muse Code's, `--task hermes-smoke` Hermes', `--task opencode-smoke` OpenCode's,
`--task antigravity-smoke` Antigravity's, `--task pi-smoke` pi's, `--task prime-agent-smoke` Prime Agent's, `--task openhands-smoke` OpenHands', `--task pydantic-ai-smoke` Pydantic AI's.
