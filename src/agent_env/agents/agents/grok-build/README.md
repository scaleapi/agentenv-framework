# Grok Build A2A agent

xAI's [Grok Build](https://docs.x.ai/build/overview) CLI, `grok`, wrapped with the `agentenv_protocol.a2a_agent`
framework, shipped in the `agents` bundle as `@local/agentenv-framework/agents/grok-build`. This directory is the whole
build context: the protocol package comes from PyPI (`requirements.txt`), and the CLI from its npm platform package,
`@xai-official/grok-linux-x64` or `-arm64`, pinned in the `Dockerfile` by version (`GROK_VERSION`) and by the package's
published sha512 integrity. The package carries the CLI, a static musl binary, brotli-compressed; the image's build
decompresses it in a stage of its own, so neither npm nor the package's postinstall runs.

Each task runs the CLI once in `/app`, headless: `grok --prompt-file <file> --output-format streaming-json
--always-approve`, the prompt's text and images as a JSON file of ACP content blocks. A context's first task starts a
session with `-s <uuid>`, and each later task resumes it with `-r <uuid>`. Each context has a `GROK_HOME` of its own,
under `$HOME/contexts/`, which holds its sessions and the `config.toml` each task writes there:

- the model, as a `[model."<key>"]` entry that sends its calls to the task's model relay, with the endpoint's name for
  it, its key from `LITELLM_API_KEY`, and `[model.headers]` (`LITELLM_EXTRA_HEADERS`) and the run's `project_id` and
  `task_id` as `x-litellm-customer-id` and `x-litellm-tags` on every call. A model the pinned CLI's catalog knows,
  `xai/grok-4.6` or `grok-4.6` say, runs under its catalog key with only its routing changed, so it keeps the label,
  effort menu, context window and compaction xAI tuned it with; a Grok model the catalog doesn't know gets the catalog
  default's settings under a label of its own, and any other model a plain entry. The model is the task's, else
  `GROK_BUILD_MODEL`, else `xai/grok-4.6`;
- every registered MCP server, the task's `peer_agents` tools included, as a remote server with its headers. Its
  `AgentEnv-Role` header is the role its registration names, unless the task has a role of its own;
- the CLI's remote config, telemetry and self-update turned off. Its environment turns off the rest of what it would
  send home, its sandbox and its folder trust, which would otherwise skip a workspace's `AGENTS.md`; it's never given an
  `XAI_API_KEY`.

Each CLI run calls the endpoint through a model relay of its own on loopback (`model_relay.py`, shared with other
agents), which forwards each call as the endpoint answered it and records it, with its model, counts and times, and the
CLI's session it came from: the main loop's, a sub-agent's or the session title's. The task's `Usage` comes from those
records.

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `GrokBuildConfig`: `model`, `effort` (`--reasoning-effort`; a level the model's menu lacks becomes the nearest it has: `max` its highest, `none` and `minimal` its lowest), `system_prompt` (`--append-system-prompt`), `output_format` (a JSON schema, as `--json-schema`, the answer checked against it), `project_id`, `task_id`, `timeout_seconds` (1800 by default), `max_turns` (`--max-turns`), `builtin_tools`, `web_tools` (below), `temperature` and `top_p` (the model's `[model."<key>"]` sampling), `model_params` (the step's own channel: `temperature`, `top_p` and `max_completion_tokens` go on the same table, the top-level fields winning), `model_settings` (laid over that table for a model the CLI doesn't know: `context_window`, `reasoning_efforts`, `system_prompt_label`, `auto_compact_threshold_percent`; never its routing), `memory` / `memory_dir` (cross-session memory, off by default and turned on by either, as `GROK_MEMORY=1` and `[memory] enabled`; `memory_dir` is a folder on the machine whose Markdown files are copied, once per context, as topics of the CLI's global memory scope, `$GROK_HOME/memory-v2/global/topics/`, its own `MEMORY.md` as `memory-index.md` since the CLI generates the scope's index) ). A task run sends the agent only the fields its card advertises, so a deploy can also set the memory folder and model settings in its environment: `GROK_BUILD_MEMORY_DIR` (the `memory_dir` default) and `GROK_BUILD_MODEL_SETTINGS` (JSON of model name to `model_settings`, so one deploy serves any model); the config's own fields win |
| `mcp-config/v1` | SDK default; written to the context's `config.toml` before each task, each server's headers as environment the file names, with a placeholder `Authorization` where it has none, which spares the first prompt the CLI's OAuth probe. A tool result reaches the model whole up to 100 KB, as Claude Code's does, rather than the CLI's 20 KB |
| `skill-config/v1` | inline and bundle skills installed as `~/.agents/skills/<name>/SKILL.md`, where the CLI finds them |
| `trajectory/v1` | the task's `streaming-json` events, live while it runs (format `grok-streaming-json/1`); `atif/1` too when the run prescribes it, built by `grok_build_atif.py` from the events and the relay's record of each call (the `calls` aux file) |
| `snapshot/v1` | `save` uploads the context's sessions folder (its sessions and the CLI's index of them) and the workspace; `load` restores them into the target context and resumes its latest session. Where tar is GNU tar, the changelog captures the workspace after each task |
| `peer-agents/v1` | SDK default: the CLI reaches the task's other agents through the SDK's `peer_agents` MCP tools |
| `attribution-probe/v1` | the `project_id` and `task_id` the last CLI run sent |
| `install/v1` | `install.sh`, into a task container (as root, the CLI working in `/app`) or onto a `vm` sandbox's Linux host: uv checked against its checksum, the CLI's npm package checked against its integrity and decompressed by the agent's own Python, and the agent's requirements in that Python, which the target's own is never replaced by. The CLI runs on any libc |
| `triggers/v1` | SDK default |

The image is `python:3.11-slim` with the CLI, `node` for the scripts the model runs (without npm or npx), `pdftoppm`,
`ripgrep`, the agent and the Python packages `model-requirements.txt` pins for the model's scripts. It starts as root
(`start-agent`), whose supervisord runs the A2A server as the `agent` user; started as another user, it runs the server
alone, as before. The CLI's state is under `/home/agent`, its `HOME`, whatever the uid.

The image follows a task env's clock as the agents README describes, once a `sync_env_clock` sets `agent_clock`. The
CLI is a static binary, which the preloaded libfaketime never reaches, so the CLI itself stays on real time: its
sessions and the times in its events keep real time. The commands the model runs read the env's time. While the clock
is armed, each CLI run's relay puts the env's date, read from `date`, where the CLI tells the model the date, and
refuses a call it can't date, so the turn fails rather than tell the model the machine's date (`grok_date.py`).

A `deploy_agent` `builtin_tools` selection picks the CLI's own tools by the ids its `--tools` and `--disallowed-tools`
take: `{"disable": "*"}` and `{"only": [...]}` become a `--tools` allowlist, which keeps `search_tool` and `use_tool`,
through which the model reaches the MCP tools agent-env gives it (and drops them too when the task gives it no MCP
server), and a list to turn off becomes `--disallowed-tools`.
The names are `GrokTool`'s in `grok_bridge.py`; a test fails when the Dockerfile's `GROK_VERSION` moves, until
`GrokTool` and `TOOLS_CLI_VERSION` move with it. A `deploy_agent` `web_tools: false` adds `--disable-web-search` and
sets `GROK_BACKEND_SEARCH=0`, which take the CLI's `web_search` and `x_search` off, whatever `builtin_tools` selects.

A task the endpoint cuts short after the CLI's own retries (a 5xx, 408 or 425, or an outage) is resumed in its session,
up to `GROK_API_ERROR_RETRIES` times (2 by default), while its time and turn limit allow. A CLI that prints nothing for
`AGENT_CLI_INACTIVITY_TIMEOUT_S` (600 by default) while no tool call runs is stopped as stalled. A background
`monitor` the model started counts as running until its timeout: the CLI prints nothing while it waits for one (a
`sleep 1500 && echo ...` to wait for a reply), though the monitor's call completes as soon as it starts.
