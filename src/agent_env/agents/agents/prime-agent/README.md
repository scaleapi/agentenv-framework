# Prime Agent A2A agent

Prime Intellect's [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) CLI, `prime-agent` (MIT), wrapped with
the `agentenv_protocol.a2a_agent` framework, shipped in the `agents` bundle as
`@local/agentenv-framework/agents/prime-agent`. This directory is the whole build context: the protocol package comes
from PyPI (`requirements.txt`), and the CLI from Prime Intellect's GitHub release, the Linux tarball for the machine's
CPU, pinned in the `Dockerfile` by version (`PRIME_AGENT_VERSION`) and by the sha256 the release's `SHA256SUMS`
publishes (`PRIME_AGENT_SHA256_X64`, `PRIME_AGENT_SHA256_ARM64`). Never the installer, which is piped into a shell.

A release publishes this agent's image as it does the other agents', at
`ghcr.io/scaleapi/agentenv-prime-agent:src-<hex>`, and a run pulls the one published for the sources installed,
building it from this folder only when it can't.

Each task runs the CLI once in `/app`, headless and without its daemon:

```
prime-agent --mode json --provider agentenv --model <model> --session-dir <agent dir>/sessions
  [--resume <agent dir>/sessions/<id>.jsonl] [--thinking <level>] [--append-system-prompt <file: system_prompt>]
  [--append-system-prompt <file: output_format's ask>] [@<image> ...]  < <prompt file>
```

Its JSON events go to stdout. Each A2A context has an agent dir of its own under `$HOME/contexts/`
(`PRIME_AGENT_CODING_AGENT_DIR`), which holds its sessions, every subagent's session under `session-artifacts/`, the
state of the CLI's harness (the memories, skills and subagent specs it refines, `harness/` and each session's own), and
the `models.json` and `settings.json` each task writes. A context's first task starts a
session, whose id the CLI prints first and the context is bound to at once; each later one resumes it by its log's path.
`PRIME_AGENT_DAEMON_SOCKET` names a socket that never exists, so the run is the CLI's own process. The task's
`system_prompt` is appended to the CLI's, never replacing it; the CLI's skills, session and harness stay on.

- `models.json` declares one provider, `agentenv`, whose `baseUrl` is the task's model relay (`<relay>/v1`, Chat
  Completions) and whose `apiKey` names an environment variable holding a placeholder: the relay sends the endpoint's
  key, `[model.headers]` (`LITELLM_EXTRA_HEADERS`) and the run's `project_id` and `task_id`, as `x-litellm-customer-id`
  and `x-litellm-tags`, on every call, so none of them reach the CLI, whose Python kernel inherits its environment and
  runs whatever the model writes. The provider isn't one Prime knows, so every value the CLI runs the model with is the
  entry's.
- **INTELLECT-4** (any id whose last segment is `intellect-4`, in any case: `PrimeIntellect/INTELLECT-4`,
  `hosted_vllm/intellect-4`, ...) runs with exactly the pinned CLI's compiled catalog entry (`crates/pa-ai/src/models_generated.rs`):
  reasoning, its effort map (`off` as `none`, `low`, `high`, `max`; the other levels clamp to the nearest), text input,
  a 1,048,576-token window and 131,072 output tokens a request, declared, so the CLI sends them all rather than capping
  a catalog value, and its compat flags (`max_tokens`, `reasoning_effort`, no developer role, no `store`, no strict
  mode). A task's `context_window` (an endpoint serving fewer tokens) replaces the window and keeps the output cap
  within half of it, and its `max_output_tokens` sets the cap.
- **Another model** reasons when the task sets an effort other than `none`/`off`, reads images, runs in the task's
  `context_window` (128,000 tokens, the CLI's own default for a models.json model, else) and writes up to
  `max_output_tokens` a request (32,000 else), which is what the CLI auto-compacts against.
- The CLI never sends `temperature` or `top_p` for a models.json model, so the endpoint's own defaults apply: for a
  vLLM server, the model's `generation_config.json`.

`settings.json` holds:

- every registered MCP server, the task's `peer_agents` tools included, as an `http` server with its headers. Its
  `AgentEnv-Role` header is the role its registration names, unless the task has a role of its own. Its bearer goes
  in an environment variable the entry names (`bearerTokenEnvVar`), as the CLI lists and calls an http server only
  when that variable holds a token; a server registered without one gets a placeholder. A name the CLI doesn't list
  (it takes `[A-Za-z0-9][A-Za-z0-9_-]{0,63}` and keeps `linear` and `notion` for its own catalog) is rewritten to one it
  does. `startupTimeoutMs` is 120 s rather than the CLI's 20 s, as an env's server may be slow to answer while its
  sandbox warms, and `callTimeoutMs` is the task's whole timeout rather than 60 s, so a long env tool isn't cut off.
  The model reaches them from its kernel (`await mcp.call_tool(...)` in `python_repl`); the system prompt lists each.
- the CLI's telemetry, its local mirror and its agent traces off. Its environment turns off the rest
  (`PI_OFFLINE`, which also stops the hourly model and MCP-plugin catalog fetches and the release check,
  `PI_SKIP_VERSION_CHECK`, `DO_NOT_TRACK`, `PRIME_AGENT_TELEMETRY=0`), and never holds `PRIME_API_KEY`,
  `PRIME_AGENT_TRACES_API_KEY` or a web-search key (`SERPER_API_KEY`, `YOU_API_KEY`);
- the bundled skills a `builtin_tools` selection leaves out, as `-<skill>/SKILL.md` in `skills`, and with
  `web_tools: false`, `bundledSkills.websearch: false`.

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `PrimeAgentConfig`: `model` (else `PRIME_AGENT_MODEL`, else `PrimeIntellect/INTELLECT-4`), `effort` (`--thinking`: `none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; below), `context_window` and `max_output_tokens` (INTELLECT-4's catalog values when unset), `system_prompt`, `output_format` (a JSON schema the system prompt asks the answer to match, checked against it), `project_id`, `task_id`, `timeout_seconds` (1800 by default), `max_turns` (the root loop's model responses), `builtin_tools`, `web_tools` |
| `mcp-config/v1` | SDK default; written to the context's `settings.json` before each task |
| `skill-config/v1` | inline and bundle skills installed as `~/.agents/skills/<name>/SKILL.md`, where the CLI finds them |
| `trajectory/v1` | the task's `--mode json` events, live while it runs (format `prime-agent-json/1`); `atif/1` too when the run prescribes it, built by `prime_agent_atif.py` (below) |
| `snapshot/v1` | `save` uploads the context's agent dir, its sessions and every subagent's, and the workspace; `load` restores them into the target context and resumes its latest session. Where tar is GNU tar, the changelog captures the workspace after each task |
| `peer-agents/v1` | SDK default: the CLI reaches the task's other agents through the SDK's `peer_agents` MCP tools |
| `attribution-probe/v1` | the `project_id` and `task_id` the last CLI run sent |
| `install/v1` | `install.sh`, into a task container (as root, the CLI working in `/app`) or onto a `vm` sandbox's Linux host: uv and the CLI fetched and checked against their sha256, the CLI's kernel built by its own bootstrap, and the agent's requirements in a Python of its own. The CLI's Linux builds are glibc binaries: a target with glibc older than 2.35, or musl (Alpine's), is refused |
| `triggers/v1` | SDK default |

**Effort.** The task's `effort` goes to `--thinking` whenever it sets one, `none` as `off`; without one the CLI runs at
its default, `medium`. The CLI runs a model at the nearest level it supports, higher first: INTELLECT-4 runs `medium`
at `high`, `xhigh` at `max`, `minimal` at `low`, and `max` reaches the endpoint as `reasoning_effort: "max"`.
INTELLECT-4's servers take `low`, `high` and `max` alone (its vLLM renderer answers any other with a 400), so `off` is
asked as `low`, and the relay asks `low` of any call that would send another value, as a subagent the model starts
with thinking off would. `--subagent-effort` is left unset: a subagent runs at the level its `rlm.spawn` asks for,
else its parent's (`crates/pa-cli/src/print_rlm.rs`), clamped to its model as the root is.

**Tools.** The CLI's one native tool is `python_repl`, a persistent Python kernel (a venv on uv's Python 3.11, built
into the image at `/opt/prime-kernel/venv`, `PRIME_AGENT_KERNEL_VENV`) whose `bash()` runs commands; everything else
the model does, editing, patching, subagents (`rlm.spawn`), images (`attach_image`), web search, is a bundled skill:
a package pre-imported into the kernel, or a document the model reads. `python_repl` has no switch, since it is how
the model runs anything, so a `builtin_tools` selection picks the bundled skills by their directory names,
`PrimeTool`'s in `prime_bridge.py`, and leaves `python_repl` and the env's MCP servers on whatever it selects; turning
`python_repl` itself off isn't possible. A test fails when the Dockerfile's `PRIME_AGENT_VERSION` moves, until
`PrimeTool` and `TOOLS_CLI_VERSION` move with it. A selection naming other agents' web tools alone, as Cooperation
Bench's `{"disable": ["WebFetch", "WebSearch"]}`, is turned by `deploy_agent` into `web_tools: false`. Web search is off
anyway unless a search provider's key is set, which agent-env never sets.

**Images.** An image the task attaches goes to a model that reads images as `@<path>`, which the CLI attaches; for
INTELLECT-4, which reads text alone, and for any other file, the prompt names its path for the model to open from its
kernel. A PDF goes as its pages' images.

**Answer.** The task's answer is the run's last assistant message with text, or without tool calls, as the CLI's own
headless runs choose it; one that ended in an error fails the task with the error. A task the endpoint cuts short after
the CLI's own retries (a 5xx, 408 or 425, or an outage) is resumed in its session, up to `PRIME_AGENT_API_ERROR_RETRIES`
times (2 by default), while its time and turn limit allow. A CLI that prints nothing and writes no session log for
`AGENT_CLI_INACTIVITY_TIMEOUT_S` (600 by default) in a run of its root loop while no tool call runs is stopped as
stalled. Between runs it may wait quietly as long as the turn's timeout allows: it holds the turn open for work the
model started, such as a Python cell auto-backgrounded past its call's wait budget, until that work's notice wakes a
continuation run. A timeout that comes then leaves the run's answer standing, since the model has answered; the
CLI's headless mode would wait on that work without end. A cancel or a timeout
kills the CLI's process group and every process under it, the kernel's commands included.

**Usage and atif/1.** Each CLI run calls the endpoint through a model relay of its own on loopback (`model_relay.py`,
shared with other agents), which counts every call, the root loop's, its subagents', its compactions' and its retries'.
The task's `Usage` comes from those records; an INTELLECT-4 call is priced at its catalog's list prices ($0.10 a million
input tokens, $0.40 output, $0.01 cache reads, cache writes as input), as the endpoints name it as LiteLLM's price map
doesn't; another model's cost is left to agent-env. `atif/1` comes from the session logs, tailed while the task runs: a
step per model call, with its thinking, text, tool calls, results and usage, each subagent's session (under
`session-artifacts/<parent session>/<child>/`) as a subagent trajectory under the `python_repl` call that spawned it,
a system step for each message the CLI puts in the model's context (the harness digest before each prompt, a resume
prompt), and a step for any relayed call no log holds.

The image is `python:3.11-slim` with the CLI under `/opt/prime-agent` (its runtime and bundled skills beside it,
`PI_PACKAGE_DIR`), uv, the kernel's venv with the Python packages `model-requirements.txt` pins for the model's
scripts, `pdftoppm`, `ripgrep` and the agent. It starts as root (`start-agent`), whose supervisord runs the A2A server
as the `agent` user; started as another user, it runs the server alone, as before. Deploy it with `memory_mb: 2048`
and `cpu: 0.5` or more: a run, the CLI and its kernel with the skills pre-imported, is estimated at 900 MB, and turns
past what memory fits wait (`PRIME_AGENT_MAX_CONCURRENT_TURNS` sets the number). The wait counts against the
turn's `timeout_seconds`, and a turn whose time runs out before it gets a slot, or while a supplied file downloads
(the partial file is removed), fails without starting.

The image follows a task env's clock as the agents README describes, once a `sync_env_clock` sets `agent_clock`. The
CLI is a glibc binary and the kernel's Python a glibc build, so the preloaded libfaketime reaches both: the date the
system prompt gives the model ("Current date:", from the system clock, `crates/pa-core/src/prompts/system_prompt.rs`),
the session logs' times and every command the model runs read the env's time. Its model calls go to the relay on
loopback, which stays direct; the kernel's MCP client and its commands go out through the egress proxy, trusting its
CA by `SSL_CERT_FILE` and by the kernel venv's certifi bundle, which the proxy's boot adds it to.
