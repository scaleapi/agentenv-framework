# Mistral Vibe A2A agent

[Mistral Vibe](https://github.com/mistralai/mistral-vibe), Mistral's coding-agent CLI, wrapped with the
`agentenv_protocol.a2a_agent` framework and shipped in the `agents` bundle as
`@local/agentenv-framework/agents/mistral-vibe`. The image installs Vibe at a pinned release (`VIBE_VERSION` in the
`Dockerfile`) in a virtualenv of its own, beside the agent.

Each task runs `vibe -p --output streaming --auto-approve --trust` once in `/app`, with the prompt on stdin. A context
has a Vibe home of its own (`$VIBE_HOME`, under `/data/vibe-a2a/contexts/`), written before each of its tasks:

- `config.toml`: the task's model, under Vibe's `mistral` backend, so Vibe calls it with its own Mistral client and
  message format, as it calls Mistral's API (its thinking sent back as content chunks); the registered MCP servers,
  as streamable-HTTP servers with their headers; the installed skills (`skill_paths`); and, for `web_tools: false`,
  Vibe's `web_fetch` and `web_search` turned off. Telemetry, update checks and Mistral's connectors are off.
- `AGENTS.md`: the task's `system_prompt`, which Vibe adds to its own system prompt as the user's instructions, so
  Vibe's own prompt stays as it ships.

A context's first task starts a Vibe session under an id derived from the context; each later task resumes it
(`--resume`).

Vibe reaches the model through a model relay of the task's own on loopback (`model_relay.py`, shared with other
agents), which sends each call to `$LITELLM_BASE_URL` with `LITELLM_API_KEY`, the headers of `LITELLM_EXTRA_HEADERS`
(a JSON object) and the run's `project_id` and `task_id` as `x-litellm-customer-id` and `x-litellm-tags`, so no
credential reaches Vibe's config. The relay asks for each streamed answer's usage (`stream_options.include_usage`),
counts every call, a subagent's included, for the task's `Usage`, and leaves out an assistant message's
`prefix: false`, Mistral's default, which an endpoint with a strict schema refuses. A call refused with a 422 naming a
message field as not allowed is sent once more without it, and the trajectory says so (`relay_resend`).

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `model` (else `VIBE_A2A_MODEL`), `effort` (Vibe's `--thinking`: `off`, `low`, `medium`, `high`, `xhigh`, `max`, sent as `reasoning_effort`; a new session's only, as Vibe keeps a resumed one's), `system_prompt`, `max_output_tokens` (the model's `max_output_tokens`; left out when it doesn't fit in `context_window`, which Vibe refuses, so no `max_tokens` is sent), `context_window` (the model's `max_context_length`, which Vibe compacts against), `max_turns` (`--max-turns`), `timeout_seconds` (`--time-limit`, 1800 by default), `web_tools`, `project_id`, `task_id` |
| `mcp-config/v1` | SDK default; each server written to the context's `config.toml`. Vibe offers MCP tools as it offers its own connectors: the model finds them with `search_tool_functions` and calls them from `run_typescript` |
| `skill-config/v1` | inline and bundle skills installed under `/data/vibe-a2a/skills/<name>/`, which every context's config names |
| `trajectory/v1` | `mistral-vibe-events/1`, live while the task runs: each line Vibe prints (`vibe_event`), and for each model call the messages it carried beyond the same Vibe session's call before it, with the tools offered on a session's first call (`model_request`), then the run's `export.json` summary (`vibe_export`) |
| `attribution-probe/v1` | the `project_id` and `task_id` the last task sent |
| `peer-agents/v1` | SDK default |

The task's answer is Vibe's last assistant message in the root session. Exit status 3 (a turn, token, price or time
limit) fails the task with `vibe.limit`; any other non-zero status fails it as an infra error.

Not implemented yet: `install/v1`, `snapshot/v1`, an `atif/1` copy of the trajectory, and the env clock (the image
runs on real time); attachments are saved under `/app/inputs/<task>/` and named in the prompt, since the agent
declares text input only.
