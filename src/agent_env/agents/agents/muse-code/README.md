# Muse Code A2A agent

Meta's [Muse Code](https://dev.meta.ai/docs/muse-code/) CLI, `muse`, wrapped with the `agentenv_protocol.a2a_agent`
framework, shipped in the `agents` bundle as `@local/agentenv-framework/agents/muse-code`. This directory is the whole
build context: the protocol package comes from PyPI (`requirements.txt`), and the CLI from Meta, Linux's static musl
build for the machine's CPU, pinned in the `Dockerfile` by version (`MUSE_VERSION`) and by its published sha256
(`MUSE_SHA256_X64`, `MUSE_SHA256_ARM64`). Never the installer or the launcher, which update the CLI in the background.

The CLI is Meta's proprietary software, under the
[Meta Model API Terms of Service](https://dev.meta.ai/legal/terms-of-service), which forbid redistributing it. So
agent-env's release never publishes this agent's image, as it does the other agents': a run builds it from this folder,
its build fetching the pinned CLI from Meta and checking its sha256, and an install fetches and checks it the same way
(`install.sh`). Building or installing it is using Meta's software under Meta's terms.

Each task runs the CLI once in `/app`, headless: `muse exec --json --yolo --disable-request-user-input --session-id
<uuid> --workspace /app --model <id> --prompt-file <file>`, the prompt's images as `--image` files. The same session id
starts the context's Muse session on its first task and resumes it on each later one. `--yolo` turns off the CLI's
approvals and its sandbox, whose bubblewrap a container can't run: the container is the boundary. Each context has an
`XDG_CONFIG_HOME` and an `XDG_DATA_HOME` of its own, under `$HOME/contexts/`, which hold its sessions and the
`settings.json` each task writes there:

- the endpoint, as `endpoint_transport`, whose `base_url` is the task's model relay and whose `auth = "bearer"` has the
  CLI send the key, `LITELLM_API_KEY`, which it reads as `META_API_KEY`. The CLI is given the model's bare id, the part
  after its last `/` (`muse-spark-1.3` for `meta_ai/muse-spark-1.3`), and Meta's own catalog, the endpoint's
  `/muse-code/models`, read once by the server and handed to the CLI by each task's relay, as an endpoint can be slow
  to serve it again and the CLI fails a run whose catalog read fails, so it runs the model with the profile, effort
  menu, context window and compaction Meta tuned it with; the relay names the model as the endpoint does on each call it forwards. The model is
  the task's, else `MUSE_CODE_MODEL`, else `meta_ai/muse-spark-1.3`. `[model.headers]` (`LITELLM_EXTRA_HEADERS`) and
  the run's `project_id` and `task_id`, as `x-litellm-customer-id` and `x-litellm-tags`, go on every call, each as
  environment the file names (`env_http_headers`);
- every registered MCP server, the task's `peer_agents` tools included, as a `streamable_http` server with its headers,
  each as environment the file names. Its `AgentEnv-Role` header is the role its registration names, unless the task
  has a role of its own;
- the CLI's telemetry and contributor mode turned off. Its environment turns off the rest of what it would send home
  and its self-update (`TBH_DISABLE_TELEMETRY`, `MUSE_NO_AUTO_UPDATE`, `MUSE_CONTRIBUTOR_MODE`), and keeps its
  credentials in files (`TBH_CREDENTIAL_BACKEND=file`).

Each CLI run calls the endpoint through a model relay of its own on loopback (`model_relay.py`, shared with other
agents), which forwards each call as the endpoint answered it and records it, with its model, counts and times, and the
CLI's session and agent role it came from: the main loop's, a sub-agent's or a background reminder's, which stay on as
the vendor's CLI runs them. The task's `Usage` comes from those records, each model's calls under the endpoint's name
for it, with their cost at the list prices Meta's catalog gives the model (`metadata["muse-code"].cost`), read once from
the endpoint's `/muse-code/models`: LiteLLM's price map names Meta's models `meta/<id>`, which an endpoint naming them
otherwise (`meta_ai/<id>`) isn't found under, so agent-env keeps this figure as the agent's own (`reported`, from the
`harness`). A model the catalog doesn't price, or a call answered without usage, leaves the task's cost to agent-env.

A video the model reads with `read_file` goes to the model through Meta's Files API, which the CLI calls on the
endpoint; an endpoint that doesn't serve it fails the task, as the CLI fails the run.

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `MuseCodeConfig`: `model`, `effort` (`--reasoning-effort`, sent only when the run sets one, `none` as `minimal`, else the CLI's default for the model, `max` for Muse Spark 1.3), `system_prompt` (`run.system_prompt_append`), `output_format` (a JSON schema, as `--output-schema`, the answer checked against it), `project_id`, `task_id`, `timeout_seconds` (1800 by default), `max_turns` (`--max-model-steps`), `builtin_tools`, `web_tools` (below) |
| `mcp-config/v1` | SDK default; written to the context's `settings.json` before each task |
| `skill-config/v1` | inline and bundle skills installed as `~/.agents/skills/<name>/SKILL.md`, where the CLI finds them |
| `trajectory/v1` | the task's `exec --json` records, live while it runs (format `muse-exec-json/1`); `atif/1` too when the run prescribes it, built by `muse_code_atif.py` from the records, the CLI's session log, tailed while it runs (the `session` aux file), and the relay's record of each call (`calls`) |
| `snapshot/v1` | `save` uploads the context's Muse sessions and the workspace; `load` restores them into the target context and resumes its latest session. Where tar is GNU tar, the changelog captures the workspace after each task |
| `peer-agents/v1` | SDK default: the CLI reaches the task's other agents through the SDK's `peer_agents` MCP tools |
| `attribution-probe/v1` | the `project_id` and `task_id` the last CLI run sent |
| `install/v1` | `install.sh`, into a task container (as root, the CLI working in `/app`) or onto a `vm` sandbox's Linux host: uv checked against its checksum, the CLI fetched from Meta and checked against its sha256, and the agent's requirements in a Python of its own, which the target's own is never replaced by. The CLI runs on any libc; a target without bash gets it from its own package manager |
| `triggers/v1` | SDK default |

The image is `python:3.11-slim` with the CLI, `node` for the scripts the model runs (without npm or npx), `pdftoppm`,
`ripgrep`, the agent and the Python packages `model-requirements.txt` pins for the model's scripts. It starts as root
(`start-agent`), whose supervisord runs the A2A server as the `agent` user; started as another user, it runs the server
alone, as before. The CLI's state is under `/home/agent`, its `HOME`, whatever the uid.

The image follows a task env's clock as the agents README describes, once a `sync_env_clock` sets `agent_clock`. The
CLI is a static binary, which the preloaded libfaketime never reaches, so the CLI itself stays on real time: its
sessions and the times in its records keep real time. The commands the model runs read the env's time. While the clock
is armed, each CLI run's relay puts the env's date, read from `date`, in the dated session-log path the CLI names to the
model, the one place it gives the model the date, and
refuses a call it can't date, so the turn fails rather than tell the model the machine's date (`muse_date.py`).

A `deploy_agent` `builtin_tools` selection picks the CLI's own tools by the names `run.toolset` takes: `{"disable":
"*"}`, `{"only": [...]}` and a list to turn off all become a `run.toolset` allowlist in `settings.json`, which keeps
the tools of each of the task env's MCP servers (`mcp__<server>__*`) when the task gives it any; a selection of none of
the CLI's own tools runs the CLI's `--preset empty`, which keeps the MCP servers' tools alone. The names are `MuseTool`'s in `muse_bridge.py`; a test fails when the Dockerfile's
`MUSE_VERSION` moves, until `MuseTool` and `TOOLS_CLI_VERSION` move with it. A `deploy_agent` `web_tools: false` adds
`--disable-web-tools` and leaves `web_search` and `web_fetch` out of any allowlist, which takes them off whatever
`builtin_tools` selects.

A task the endpoint cuts short after the CLI's own retries (a 5xx, 408 or 425, or an outage) is resumed in its session,
up to `MUSE_API_ERROR_RETRIES` times (2 by default), while its time and step limit allow. A CLI that prints nothing for
`AGENT_CLI_INACTIVITY_TIMEOUT_S` (600 by default) while no tool call runs is stopped as stalled.
