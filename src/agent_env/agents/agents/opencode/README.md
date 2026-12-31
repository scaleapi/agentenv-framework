# OpenCode A2A agent

The [OpenCode](https://github.com/anomalyco/opencode) CLI wrapped with the `agentenv_protocol.a2a_agent` framework,
shipped in the `agents` bundle as `@local/agentenv-framework/agents/opencode`. This directory is the whole build
context: the protocol package comes from PyPI (`requirements.txt`), Node is pinned by version and checksum in the
`Dockerfile`, and the OpenCode CLI by `package-lock.json`.

Each task runs `opencode run --format json` once in `/app`. A context's first task starts an OpenCode session, and each
later task resumes it with `-s <session_id>`; each context keeps its sessions in a data directory of its own, under
`$HOME/sessions/`. Text parts are the prompt, and file parts are written under `/app/inputs/<task>/` and attached with
`--file`; a PDF goes as its pages' PNGs, rendered with `pdftoppm` where it is installed. The task's answer is the text
of the last model response that wrote any, as Codex and Claude Code answer, not what the steps before it said along
the way. Turns of different contexts run at once, as many as memory fits at about 900 MB each past the first 1 GB (`OPENCODE_MAX_CONCURRENT_TURNS` sets the
number), and a context's turns one at a time.

The CLI retries a model request that fails, but not a stream the endpoint breaks after it started: an error chunk,
which reaches it as an `UnknownError`, or a dropped connection, which ends its step without a reason. Such a task is
resumed in its session, with a message saying the turn was interrupted, up to `OPENCODE_API_ERROR_RETRIES` times (2 by
default) while the task's deadline allows; its trajectory holds every attempt's events.

The CLI's bash tool tells the model to work in `$TMPDIR/opencode`, which the CLI creates when it starts; the image keeps
none of its own, so it is the agent's user's.

Each run's settings reach the CLI as `OPENCODE_CONFIG_CONTENT`, so nothing but the system prompt is written for it on
disk:

- the task's `system_prompt`, written to `system-prompt.md` in the context's data directory and named in
  `instructions`, so it reaches the model as system instructions rather than as the user's words;

- the model endpoint, `$LITELLM_BASE_URL/v1`, with its key from `LITELLM_API_KEY`, `[model.headers]`
  (`LITELLM_EXTRA_HEADERS`) and the run's `project_id` and `task_id` as `x-litellm-customer-id` and `x-litellm-tags` on
  every model call. The run's tags join an `x-litellm-tags` that `[model.headers]` names, whose own keys, such as
  `taskId`, win. Each model is called on its vendor's API, as its own harness calls it, through the provider the CLI
  bundles for it (`model_api`): a Claude model on Anthropic's Messages API (`@ai-sdk/anthropic`, `/v1/messages`), as
  Claude Code does, with the betas OpenCode's own Anthropic provider sends (interleaved thinking, fine-grained tool streaming); a GPT model, bare or `openai/` or `azure/`, on OpenAI's Responses API (`@ai-sdk/openai`,
  `/v1/responses`, nothing stored at the provider and the reasoning carried back encrypted), as Codex does; and any
  other, an open-weights `gpt-oss` included, on chat completions (`@ai-sdk/openai-compatible`), where each call asks
  LiteLLM to drop `tool_choice`, which some providers refuse. LiteLLM's chat completions refuse GPT-6.2's `max`
  effort and drop Claude's signed thinking from the history; on their own APIs both are kept. The provider reaches it through a model relay of the task's own on loopback (`model_relay.py`, shared with other
  agents), which forwards each call as the endpoint answered it (on chat completions, an answer whose message content is a
  list of parts, as Mistral's reasoning models send, is given as a string, its thinking as `reasoning_content`, since
  `@ai-sdk/openai-compatible` takes only a string) and counts it from the answer's usage: every step, a
  subagent's session's, compaction's, the session title's and an answered retry's. The task's `Usage` is their sum,
  `input_tokens` counting the cache; a call answered without usage is counted in `unreported_calls`, and a refused one
  counts nothing.
- the model: the task's, else `OPENCODE_MODEL`, else `anthropic/claude-sonnet-5-5`;
- the model's input: `OPENCODE_INPUT_MODALITIES` (comma-separated, from `text`, `image`, `pdf`, `audio`, `video`;
  `text` always among them), else `text` alone for a text-only model (`amazon.ergo-*`), else `text,image`. The CLI
  gives a model that doesn't declare `image` the text `ERROR: Cannot read image` in place of an image, from an
  attachment or a tool result, so an endpoint that refuses image input never gets one;
- every registered MCP server, the task's `peer_agents` tools included, as a remote server. Its `AgentEnv-Role` header
  is the role its registration names, unless the task has a role of its own. The CLI reaches them through a relay of
  the task's own on loopback, which passes every request and answer on as it is but for a tool result's embedded file
  that has text, which goes as a text resource, whose text the CLI puts in the tool result: a text file's bytes (a
  `.txt`, a `.csv`), a PDF's text, by `pdftotext` (poppler's, which the image has), and, as a fallback for Office files that
  still arrive as bytes (`gdrive_download_file`, or a Drive image built before the server converted them), a `.docx` as
  the Drive server's Markdown and an `.xlsx` as its per-sheet CSV, so the text matches what `gdrive_read_file` gives for
  the same file; read from their XML parts with the standard library, within caps on entries and unpacked bytes.
  OpenCode drops an embedded
  file of any type but an image or a PDF, and gives a PDF only to a model that declares PDF input, so the model never
  saw such a file. Images, and files with no text (binary, a scanned PDF), go on as they came. A legacy HTTP+SSE
  server's stream names its messages' endpoint at the relay, which sends them on to the server;
- every tool allowed, and the one that asks the user a question denied.

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `OpenCodeConfig`: `model`, `api` (`messages`, `responses` or `chat`: the API the model is called on, for a model whose name doesn't say its family, such as a gateway's own alias; by default the one its name picks), `effort` (`reasoning_effort` on chat completions; `reasoning.effort` with the reasoning's summary on the Responses API, as Codex asks it; adaptive thinking at `output_config.effort` on the Messages API, its thinking summarized rather than left out, as Claude Code sends it, `minimal` there being `low` and `none` no thinking, as LiteLLM made them; none of them without an effort. A model that refuses what it was asked is asked what its refusal says it takes, the call sent again and the model's later calls asking that from the start: a Claude model without adaptive thinking thinks within the budget LiteLLM gave each effort, 1,024 to 16,384 tokens, and an effort level a model doesn't take, in Anthropic's, OpenAI's or LiteLLM's words, is the nearest it takes at or below it, never `none` unless asked; what each call was sent instead goes on its record, `sent`, as the effort of its atif/1 step, and what the model's refusals taught goes with the turn's usage, `provider_details.adapted`), `max_output_tokens` (prompt_agent's field of that name: the output tokens, reasoning included, one model request may produce; by default, as each vendor's harness asks: a Claude model 128,000, Claude Code's limit for every current Claude model, which the CLI's Anthropic provider lowers to the limit of a model it knows and an endpoint's refusal ("max_tokens: 128000 > 64000, which is the maximum allowed...") to the limit it names, the call sent again and later ones asking that; a GPT model no cap, as Codex sends none, the relay taking out the CLI's; any other model the CLI's 32,000; it sets `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`, the cap of a model whose `limit.output` is 0 or absent. A task whose last step stops at the cap fails with `output_token_limit`), `context_window` (prompt_agent's field of that name: the window the CLI auto-compacts a session against, written as the model's `limit` with `context` and `input` the window and `output` 0, so the output cap above is unchanged; the pinned CLI compacts once a call's prompt reaches the window less 20,000 tokens and goes on with the turn, whose answer is what the model says after the compaction (else its own words before it), never the summary. A window the session's context is still past right after a compaction fails the task with `context_window_too_small` instead of compacting on every step. Unset, the config declares no `limit` and the CLI never compacts), `system_prompt`, `output_format` (a JSON schema the answer is checked against), `project_id`, `task_id`, `timeout_seconds` (1800 by default), `max_turns` (the steps, model requests, a task may make, as Claude Code's `--max-turns`: once the last one asks for another, the CLI is killed and the task fails with `Reached maximum number of turns (N)`. OpenCode v1's own `steps` limit isn't used, since it doesn't stop a model that keeps calling tools), `builtin_tools`, `web_tools` (below) |
| `mcp-config/v1` | SDK default; each server passed to the task's CLI |
| `skill-config/v1` | inline and bundle skills installed as `$XDG_CONFIG_HOME/opencode/skills/<name>/`, where OpenCode finds them |
| `trajectory/v1` | the task's `opencode run --format json` events, live while it runs (format `opencode-events/1`); `atif/1` too when the run prescribes it, built by `opencode_atif.py` from the events, the relay's record of each call (the `calls` aux file), so the title's, the sub-agents' and the refused calls are steps too, and each sub-agent session a task call ran, which the events leave out (the `subagents` aux file: its steps' parts, read from the CLI's session store, `opencode.db`, once the call ended), embedded with its own calls and results, each step joined to its model call by its counts, so sub-agents run at once are told apart, or, where no counts tell (a step cut short, an endpoint that sends no usage), by its sub-agent's model and when the call began; such a task's CLI also prints the model's reasoning (`--thinking`) |
| `snapshot/v1` | `save` exports the context's session with `opencode export` and archives `/app`, once no task runs; `load` imports the session into the target context with `opencode import` and replaces `/app`'s contents, so a failed import leaves the workspace as it was. Where `tar` is GNU tar, the changelog too: an incremental archive of its roots after each task, with the roots the task removed, uploaded through the namespace grant, and applied in order, the removed roots removed; an increment is a whole task's changes, since OpenCode has no hook after each tool call, and conversation state is outside the roots |
| `peer-agents/v1` | SDK default: the CLI reaches the task's other agents through the SDK's `peer_agents` MCP tools |
| `attribution-probe/v1` | the `project_id` and `task_id` the last CLI run sent |
| `install/v1` | `install.sh`, into a task container (as root, the CLI working in `/app`) or onto a `vm` sandbox's Linux host: Node and uv checked against their checksums, the CLI from `package-lock.json` and the agent's requirements in a Python of its own, which the target's own Node and Python are never replaced by; the model's commands get the agent's where the target has none. Node's builds need glibc |

The image is `python:3.11-slim` with Node, `pdftoppm`, the CLI and the agent, running as the `agent` user. OpenCode's
state is under `/data`, its `HOME`, whatever the uid.

A `deploy_agent` `builtin_tools` selection picks the CLI's own tools through the config's `permission`, which leaves a
denied tool out of the model's tool list rather than refusing it when called. `{"disable": "*"}` and `{"only": [...]}`
deny every tool but those named and the tools of the MCP servers agent-env gives the agent (`<server>_*`), a list to
turn off denies those alone, and `question` is denied in every case. The CLI's checks that aren't tools stay
allowed, as they are without a selection: `external_directory`, which a file tool asks before it touches a path outside
the workspace, and `doom_loop`. The names are `OpenCodeTool`'s in
`opencode_bridge.py`, the CLI's permission names: `edit` also covers `write` and `apply_patch`, which can't be selected
alone, and `read` covers the MCP resource tools. A test fails when package.json's `opencode-ai` moves, until
`OpenCodeTool` and `TOOLS_CLI_VERSION` move with it.

A `deploy_agent` `web_tools: false` denies the CLI's web tools, `websearch` and `webfetch`, in the same `permission`,
whatever `builtin_tools` selects.
