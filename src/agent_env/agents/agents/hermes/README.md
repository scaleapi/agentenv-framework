# Hermes Agent A2A agent

Nous Research's [Hermes Agent](https://github.com/NousResearch/hermes-agent) wrapped with the
`agentenv_protocol.a2a_agent` framework, shipped in the `agents` bundle as `@local/agentenv-framework/agents/hermes`.
This directory is the whole build context: the protocol package comes from PyPI (`requirements.txt`), and Hermes from
its own installer at a pinned release, checked against its checksum, in the `Dockerfile` (`HERMES_COMMIT`, the
`v0.22.5` release).

Each context is a Hermes profile of its own, `$HERMES_ROOT/profiles/ctx-<hash>/`, with its own config, sessions and
memory. Each task runs `hermes agentenv turn` once in `/app`, a command the agent's Hermes plugin, `agentenv_plugin/`,
adds: it runs the turn in its own process, as `hermes -z` does, rather than handing it to a Hermes gateway, so the turn
ends with that process and a timeout or cancel that kills it, and everything it started, stops the turn. A context's
first task starts a Hermes session, and each later task resumes it with `--resume <session_id>`. Text parts are the
prompt, and file parts are written under `/app/inputs/<task>/` and named in it, for Hermes' file and vision tools; a
PDF goes with its pages' PNGs, rendered with `pdftoppm`. Turns of different contexts run at once, as many as memory fits
at about 400 MB each past the first 1 GB (`HERMES_MAX_CONCURRENT_TURNS` sets the number), and a context's turns one at
a time; a task's files are downloaded and rendered only once it has a turn's slot, so they count against that number.

The profile's `config.yaml` is written before each turn, readable by its owner alone:

- the model endpoint, `$LITELLM_BASE_URL/v1`, as a custom OpenAI-compatible provider with its key (`LITELLM_API_KEY`,
  written as the provider's `api_key`), `[model.headers]` (`LITELLM_EXTRA_HEADERS`) and the run's `project_id` and
  `task_id` as
  `x-litellm-customer-id` and `x-litellm-tags` on every model call, Hermes' auxiliary calls (titles, compression,
  vision) included. The run's tags join an `x-litellm-tags` that `[model.headers]` names, whose own keys, such as
  `taskId`, win;
- the model: the task's, else `HERMES_MODEL`, else `anthropic/claude-sonnet-4-6`;
- every registered MCP server, the task's `peer_agents` tools included, as a remote server. Its `AgentEnv-Role` header
  is the role its registration names, unless the task has a role of its own;
- the skills agent-env installed, as an external skills folder, and the `agentenv` plugin enabled.

The task's `system_prompt` is the profile's `SOUL.md`, the slot Hermes' own identity fills, so it reaches the model as
the system prompt; a session keeps the system prompt it started with, as Hermes does. A turn with no system prompt gets
Hermes' own back. Hermes runs non-interactively: dangerous-command approvals are bypassed, and its `clarify` tool tells
the model no one is there to answer.

Hermes' environment, and so every command it runs, holds no credential (`hermes_bridge.withheld`): not the model's key
or headers, which reach it in the profile's config, nor the agent's control token, the object store's AWS credentials,
or any variable named with `KEY`, `SECRET` or `TOKEN`, in any case, as Codex's default excludes match them. Hermes' own
scrubs of its commands' environments go by name, and none names `LITELLM_API_KEY`. A task can't hand Hermes' own tools a
key in the environment either. The commands run as Hermes' user, so the profile's config and the server's process are
still theirs to read.

| Extension | Implementation |
|---|---|
| `agent-config/v1` | `HermesConfig`: `model`, `effort` (Hermes' `--reasoning`), `system_prompt`, `output_format` (a JSON schema the answer is checked against), `project_id`, `task_id`, `timeout_seconds` (1800 by default), `builtin_tools` (below), `web_tools` (`false` turns off Hermes' `web`, `search`, `browser` and `x_search` toolsets with `agent.disabled_toolsets`), and Hermes tuned's `native_transports`, `context_window` and `compaction_threshold` (below) |
| `mcp-config/v1` | SDK default; each server written to the turn's profile config |
| `skill-config/v1` | inline and bundle skills installed under `$HERMES_ROOT/agentenv-skills/<name>/`, which every profile reads as `skills.external_dirs` |
| `trajectory/v1` | the turn's Hermes plugin hook events (`on_session_start`, `pre_tool_call`, `post_tool_call` with the images its result names in Hermes' media cache (`MEDIA:<path>`, as Hermes hands a screenshot to a model whose route takes no images), `post_api_request` with each model call's start, usage and assistant message whole, `api_request_error`, `post_auxiliary_call` for each title, compression or vision call, `subagent_start`, `subagent_stop`, `post_compaction`, `post_llm_call`, `on_session_end`), live while it runs (format `hermes-hook-events/1`); `atif/1` too when the run prescribes it, built from them by `hermes_atif.py` with the turn's effort and Hermes' cost as `turn` aux records: a step per model call, auxiliary ones included, each `delegate_task` child a sub-agent. An auxiliary call's step is written before a response not yet written, so the turn's answer stays its last step, as the protocol reads the reply there, rather than repeated in a step the SDK adds: a first turn's title call, which Hermes makes after its last response began, comes before that response, its time later |
| `snapshot/v1` | `save` archives the context's profile (its sessions database, memory and `SOUL.md`; not the config, caches or logs Hermes rebuilds) with its session id, and `/app`, once no task runs; `load` restores the profile into the target context and replaces `/app`'s contents, both or neither, so a failed load leaves the context's profile, session and workspace as they were. No changelog |
| `peer-agents/v1` | SDK default: Hermes reaches the task's other agents through the SDK's `peer_agents` MCP tools |
| `attribution-probe/v1` | the `project_id` and `task_id` the last turn sent |

A turn's usage counts every model call the turn made: its main calls and its auxiliary ones (title generation,
compression), as Hermes' usage file reports them, and a `delegate_task` child's, main and auxiliary, which the file
leaves out, from their `post_api_request` and `post_auxiliary_call` events. A turn killed before it wrote the file keeps the calls its events
counted, auxiliary ones included, marked as a lower bound. The turn's counts are its model's (`Usage.models`): Hermes runs its auxiliary tasks on the main model and a
child inherits it, as the profile pins no other, so a turn whose calls named several models gives no breakdown. Hermes'
estimated cost is kept only where it priced the calls. The profile turns Hermes' background review off:
its fork outlives the turn's process, which kills it before it reports what the proxy billed. The image is
`python:3.11-slim` with Hermes, `pdftoppm` and the agent. It starts as root, which runs the env clock's follower and
egress proxy under supervisord (`start-agent`, `root.conf`), and the A2A server and Hermes run as the `agent` user, on
Modal too; started as another user, it runs the A2A server alone as that user. A server that exits, for any reason,
stops supervisord and the container with it, as when the server was the container's process, so the run fails at
once; the follower and the proxy restart in place. Hermes' runtime (its own Python, Node and ripgrep) and the profiles
are under `/data/.hermes`, whatever the uid. It has no `install/v1`.

A `deploy_agent` `builtin_tools` selection turns Hermes' own tools off by toolset, with the profile's
`agent.disabled_toolsets`, which Hermes subtracts from a turn's tools last. A list to turn off names whole toolsets'
tools: `cronjob_manage` (`cronjob`), `delegate_task` (`delegation`, its sub-agents), `terminal` and `process_manage`
(`terminal`), the four file tools (`file`), the three skills tools and the kanban tools each go together, and a list
that names part of a toolset is refused. `{"only": [...]}` turns off every toolset but those whose tools it names, and
`{"disable": "*"}` all of them; both turn the web toolsets off as well. The names are `HermesTool`'s in
`hermes_bridge.py`: the core tools of the Hermes commit the Dockerfile pins but the web's, which `web_tools` turns off, so
a selection naming another agent's web tool turns them off through `deploy_agent`. The MCP tools agent-env gives the
agent stay with any selection. A test fails when the Dockerfile's `HERMES_COMMIT` moves, until `TOOLSETS_COMMIT` moves
with it.

## Hermes as shipped and Hermes tuned

One image serves two variants. Hermes as shipped is the image with none of Hermes tuned's settings: chat completions
for every model, the run's effort as given, the window Hermes guesses, and Hermes' own compaction threshold, so its
profile config is the one this agent wrote before the settings existed (a test holds it to that byte for byte). Hermes tuned turns them on, each its own
`HermesConfig` field and off when unset. A registration, which is for one model, turns them on for every task it runs
through its `default_env_vars`, which the server reads as it starts; a task's agent-config can set any of them:

| Setting | Registration variable | Effect |
|---|---|---|
| `native_transports` | `AGENTENV_HERMES_NATIVE_TRANSPORTS=1` | A Claude model goes through Anthropic's Messages API (`anthropic_messages`), which carries its signed thinking from one call to the next, and GPT, Grok (`xai/`) and Muse (`meta_ai/`) through OpenAI's Responses API (`codex_responses`), which carries their encrypted reasoning (chat completions returns none of it for these three), all through the proxy; every other model, gpt-oss included, stays on `chat_completions` (`hermes_bridge.transport`). Claude and Gemini on their makers' own APIs (`claude-*` or `anthropic/claude-*`, `gemini-*` or `gemini/*`) go to the proxy's passthroughs, the endpoints the neutral harness sends them to (`hermes_bridge.provider_api`): Claude to `<proxy>/anthropic/v1/messages`, which relays the request to Anthropic as it is, each thinking block bound to the conversation before it (`thinking.block_binding`, dropped rather than refused on a changed history, under the beta `thinking-binding-controls-2026-08-01`, which replaces the two betas Hermes sends), and Gemini to `<proxy>/gemini/v1beta/models/<model>:streamGenerateContent`, through Hermes' native Gemini client, which keeps Gemini's thought signatures on the parts they came on (chat completions drops them) and sends the run's effort as `thinkingConfig.thinkingLevel` with thoughts included. A refused thinking replay is called again once without it: Hermes' own recovery for Claude's (it drops the refused blocks for the rest of the session), the image's edit for Gemini's (the request again with each model turn that carried a signature rebuilt as its text and calls, Google's placeholder signature on its first call, as the neutral harness resends it). Every tuned call carries the run's tags in `x-smig-tags` too, which the gateway behind the proxy reads. Hermes replays reasoning items without their ids, with `store: false`, and on a refused replay (Muse's "not issued to this caller" when the router serves a later call from another gateway) drops the item and calls again. Each model is also sent its family's level of the run's effort, as the neutral harness v24 sends it (`hermes_bridge.EFFORTS`): for a run's max, Claude, GPT-6, Muse and the open-weight models max, Gemini 4 neon xhigh, other Gemini high, Grok xhigh; Hermes itself would send all of them max. For a Claude turn the bridge names the proxy's host to Hermes, whose check for a Claude platform (Bedrock, Vertex AI, Azure AI Foundry) the image edits to take it (`patch_hermes.py`): on any other host Hermes strips the thinking of earlier calls as an unknown relay's. For a Gemini turn it names the passthrough, which the image's edit has Hermes' native Gemini client, made for Google's own hosts, serve. The image installs Hermes' optional `anthropic` extra, `anthropic==0.87.0` and `docstring-parser==0.18.0` as Hermes' `uv.lock` pins them, which Hermes would otherwise install at first use and can't as the agent's user. A tuned turn also hands images to the model in the conversation (`model.supports_vision`, `agent.image_input_mode: native`) for every model but a text-only one (`hermes_bridge.TEXT_ONLY_MODELS`, the neutral harness's list: Amazon Ergo), where Hermes as shipped takes a model on its custom provider as text-only unless its catalog knows it. A file an MCP tool returns is cached under a name ending in its type's extension (gmail's attachment URIs end `att_0001`, which `read_file` refused as binary), and a PDF's tool result carries each page's text (`pdftotext -layout`, a block a page) and an image of each of its first 3 pages (`pdftoppm`, 1568 px on the long edge), which Hermes attaches to the result for a model that takes images: what the neutral harness v24 sends a route that takes no PDF files, with its limits (`patch_hermes.py`, `AGENTENV_HERMES_MCP_FILES`). On an armed clock, a tuned turn's commands read and set file times on the env's clock (The env's clock, below) |
| `context_window` | `AGENTENV_HERMES_CONTEXT_WINDOW=<tokens>` | The profile's `model.context_length`, in place of the window Hermes works out for the model (256K when it finds none). A step's `context_window`, which `always_on` and `prompt_agent` send, wins; a step that sets none sends null, which takes the registration's |
| `compaction_threshold` | `AGENTENV_HERMES_COMPACTION_THRESHOLD=<share>` | The profile's `compression.threshold`, the share of the window at which Hermes compacts. Unset, Hermes' own: 0.50, which it raises to 0.75 for a window under 512K |

The edits to Hermes are made at build and each replaces text that must occur exactly once at the Hermes commit
`PATCH_HERMES_COMMIT` names, which a test holds to `HERMES_COMMIT`. Without the bridge's variables the edited checks take
no endpoint and the edited calls send what Hermes sends, so Hermes as shipped runs Hermes' own.

## The env's clock

The image follows a task env's clock as the agents README describes (`../../README.md`), with one difference: Hermes
itself stays on real time and the commands it runs follow the env's clock, as Codex's, OpenCode's and Antigravity's
CLIs do. Its card serves clock/v1's `sync_time`, so `sync_env_clock` with `agent_clock` (or `require_agent_clock`) has
it follow.

- **Off by default.** Without `agent_clock` on `sync_env_clock`, a turn runs as it would without the clock:
  `hermes agentenv turn` with the same flags, the server's environment less its credentials and a profile config with
  nothing of the clock's, on real time, with no proxy variables. The server's environment is supervisord's, which adds its
  `SUPERVISOR_*` variables, `USER`, `LOGNAME` and `AGENTENV_EGRESS_PROXY`, and points TLS trust at agent-env's bundles
  (`root.conf`).
- **Opted in.** While the agent follows an armed clock, the bridge starts each turn with the command Hermes' launcher
  runs, Hermes' own Python, rather than the launcher, a shell script, so the real-time marker reaches Hermes and not the
  shell, and passes `--env-clock` (`hermes_bridge.cli_command`). Every command Hermes starts, the model's `date`,
  shell and `execute_code` scripts among them, reads the env's time, and goes out through the egress proxy with Hermes,
  as the shared rule (`agent_egress.egress_env`) has it for the model endpoint and every MCP server. `execute_code`
  hands its scripts only a few variables of its own choosing, so the turn's config names the proxy's, its CA's and the
  task's zone (`TZ`) for it (`terminal.env_passthrough`). The image's build reads the pinned release's launcher, so a
  Hermes bump that changes its shape fails the build rather than a turn.
- **Why Hermes stays on real time.** Hermes compares its clock with times it didn't make on that clock in many places:
  its scratch folder (`TMPDIR`), pruned at each start of entries idle for 24 hours and the processes running in them;
  its spill files and large tool results, deleted past 7 days and `sessions.retention_days`; its checkpoints, past
  their retention; the turn's lease, which stops the turn when the clock jumps past the lease's deadline or runs a few
  times fast; and the stream stall check, which drops a model stream the clock jumps past. Each runs in Hermes' own
  process against real file times or real elapsed time, so on real time a conversation keeps its history and files at
  any date, jump or rate the env's clock takes.
- **The date the model sees.** With `--env-clock`, the plugin has Hermes read the date it shows the model, its
  `Conversation started` line (and `Today's date` after a rebuild) and the date its compaction summary carries, from a
  `date` it runs, which follows the env's clock; the session ids it mints, a compaction's new one included, whose stamp
  gives the start date, are stamped from it too. It does so by replacing `hermes_time.datetime` and
  `hermes_state_ids.new_session_id` (with the copies Hermes' modules bound by import), names a test holds to the
  release the Dockerfile pins. A `date` that fails or takes more than 5 s fails the turn rather than show the model the
  machine's date. Hermes writes that line when a session starts and keeps it, as it does on any clock, so a session
  started before the clock was armed keeps the real date it started on until Hermes rebuilds its prompt. Other times
  Hermes reports itself, such as the dates `session_search` lists and its trajectory events' timestamps, are real, as
  files' modification times are on Hermes as shipped (below).
- **File times (Hermes tuned).** As shipped, a command reads files' real times: `ls -la` shows the machine's date on a
  file made a moment ago. On a tuned turn on an armed clock, the commands Hermes runs (shell, `execute_code`'s scripts
  and what they start) have them on the env's clock, as the neutral harness v24's shell does (`file_times.py`): the
  image's libfaketime is its file-times build (`build.sh --file-times`), which for a process started with
  `AGENTENV_FILE_TIMES=1`, the marker the bridge gives such a turn, moves what `stat` returns (ls, stat, find, Python's
  `os.stat` and `pathlib`, Node's) forward by the clock's offset, to the nanosecond, and the times it sets (touch,
  `touch -d`, `cp -p`, `os.utime`) back by it, so the disk keeps real times; Hermes' own process and Hermes as shipped's
  commands see them real. A file keeps the time it showed when the clock is set: as the neutral harness re-stamps its
  work folder each wake whose offset changed, a tuned turn on a clock set since the workspace was last re-stamped (a new
  universe time, anchor or rate on the clock's page) first re-stamps the workspace (`/app`), each entry moved by the
  offset it shows its times at less the new one (the offset the workspace was put on, or for an entry written since, the
  clock's as it was written, so a file made on a frozen clock keeps the time it read then; a change of permissions or
  name alone moves none), every entry once (a link's own times, a file with several links once; a folder it can't read,
  or deeper than 64, keeps its contents' times), with no turn or snapshot in it meanwhile, and its commands wait until
  that and the neutral harness's clock check (`date`, Python's time, a new file's time by `stat` and by Python, within 6
  s of the env's time over the check, which a clock at a high rate runs on by more than that) are done; a workspace that
  can't be opened, or a check that fails, fails the turn rather than run it off the clock. The turn then holds the
  workspace with the turns of other contexts, finding it still on the clock first: a snapshot or a clock set since its
  re-stamp has it re-stamped again. A frozen clock's offset, or one's at another rate, moves on with the real time while
  its setting stays, and no turn re-stamps for that, which would take the workspace from every running turn for each one
  that starts; until the clock is set again a file reads its time on disk plus the offset as it is read, as the library
  computes it. The workspace's offset, the setting it was taken on and when are kept in Hermes' home
  (`agentenv-file-times.json`), replaced in one step and written once a re-stamp ends, so a restart never applies one
  twice: one cut short is finished first, each entry it moved already told by its change time. With no record, nothing
  ever moved the workspace's times, and the first turn on an armed clock takes its offset as the workspace's, as the
  neutral harness's first wake does. A snapshot holds on disk the times its files showed (the workspace is put back on
  real time before it is saved), and a loaded one is at offset 0, so its files read those times at the next turn's
  offset. Programs that call the kernel themselves (Go's, static binaries) see real times.
- **A clock armed mid-turn.** The command and environment are chosen as a turn starts. A turn already running when the
  clock is armed was started as an unarmed turn is, through the launcher with no marker, so its Hermes follows the
  env's clock from then on, without the proxy. Its own model and MCP calls then check certificates on the env's
  clock: Hermes' Python carries its own OpenSSL, which agent-env's TLS shim doesn't reach, so at a date outside the
  endpoint's certificate they fail (`APIConnectionError: Connection error.`), and its turn lease or stall check may
  stop it too (`Session turn lease ...`). The turn ends with that error, the conversation keeps its history, and the
  next turn is armed. Arm the clock before the turn that needs it.
