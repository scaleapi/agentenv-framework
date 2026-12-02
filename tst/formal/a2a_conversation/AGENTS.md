# AGENTS.md: model-checking a prompt step's A2A conversation record

How to check a change to how `prompt_agent` opens, records and closes its A2A conversation against the TLA+ model in
this directory. The repository-wide rules are in the root `AGENTS.md`.

`ConversationLifecycle.tla` models one `prompt_agent` step's record in the `agent_env_a2a_conversations` collection,
the step that owns it (`PromptAgentTaskStep._converse`), a scheduler retry of the step under the same instance id, a
process that dies mid-step, and a human peer's A2A endpoint that records its own turns through the same store and may
close the conversation. Each store writer is one action: each loops on a `rev` compare-and-swap that rereads and
recomputes on every attempt, so a lost attempt writes nothing. TLC, the TLA+ model checker, explores every order of
those actors' calls.

The model covers a step that sets `context_id`. Only that step keeps one conversation id across the runs of an
instance, so only its re-run reopens the conversation a killed run left. A step without `context_id` gets a new id on
each run, and the killed run's record stays active. The companion change in #937 closes that record when the step
runs again; this model does not check it.

TLC checks six invariants:

- `EndedStepLeavesConversationClosed`. When the step ends for any reason (it returns, times out, is cancelled or
  raises), its conversation is closed. If it is left active and pending, `list_pending` keeps listing a dead run as
  waiting for a reply, and its working task never ends.
- `ClosedConversationGainsNoTask`. A closed conversation never gains a task. If it does, the record holds a working
  task and `pending=True` that no one will answer.
- `CompletedTaskWasNotAFailedTurn`. A task recorded `completed` was not a turn the agent failed. If it was, a reader
  of the record (a `tasks/get` served from it, a grader) sees a failed turn as a success.
- `StepTurnRefusedOnlyAfterOthersClose`. The store refuses the step's turn only when someone other than the step
  closed the conversation during this run. If it refuses otherwise, a retry finds the conversation its own earlier run
  closed and sends nothing.
- `ReplyEndsItsOwnTask`. The agent's reply ends the step's task for that turn. `complete_a2a_task` ends the oldest
  working task, so if an earlier run left one working, the retry's reply is stored against the earlier run's turn and
  the retry's own turn stays working.
- `StepThatSentNothingFails`. A run of the step that sent the agent nothing does not end as a success. If it does, the
  step records an empty answer and a grader grades nothing.

## Configs and the expected result

Every config runs with two runs of the step, two turns each, at most one close by the peer and at most one process
death. `check.sh` runs each config once per invariant.

| Config | What it models | Breaks |
| --- | --- | --- |
| `before-fix.cfg` | the code before the fix: no close on exceptions, no status check, every reply recorded `completed`, no reopen | the first three invariants and `ReplyEndsItsOwnTask` |
| `fixed.cfg` | the code as it is | nothing (39,211 distinct states) |
| `mutant-no-finally.cfg` | no close in the `finally` | `EndedStepLeavesConversationClosed` |
| `mutant-close-after-live-end.cfg` | the `finally` awaits `live_turns.end()` before it closes | `EndedStepLeavesConversationClosed` (a cancellation during that await skips the close) |
| `mutant-no-guard.cfg` | no status check in `add_a2a_task` | `ClosedConversationGainsNoTask` |
| `mutant-no-guard-no-peer-close.cfg` | the same, with a peer that never closes | `ClosedConversationGainsNoTask` (the peer records the step's message after the step closed) |
| `mutant-no-end-state.cfg` | no `state=` in `complete_a2a_task` | `CompletedTaskWasNotAFailedTurn` |
| `mutant-no-reopen.cfg` | no `reopen` on a re-run | `StepTurnRefusedOnlyAfterOthersClose`, `ReplyEndsItsOwnTask` |
| `mutant-reopen-keeps-left-tasks.cfg` | `reopen` that does not cancel the working tasks a killed run left | `ReplyEndsItsOwnTask` |
| `mutant-no-first-turn-failure.cfg` | a refused first turn ends the loop instead of raising | `StepThatSentNothingFails` |
| `known-gap-late-peer-record.cfg` | the code as it is, where the peer's endpoint may record an earlier run's message after the retry reopened | `ReplyEndsItsOwnTask` |

The last row is a gap in the code, not in the model. The earlier run asks the peer and dies or raises before the
peer's endpoint records the ask. The retry reopens the conversation, and the endpoint then appends the earlier ask
ahead of the retry's turn. The retry's reply ends that ask, because `complete_a2a_task` ends the oldest working task.
Every other config keeps the endpoint to the current run's messages (`LatePeerRecord = FALSE`).

## When to run it

Run the check when a change touches a function in this table. Each action's comment in `ConversationLifecycle.tla`
cites the lines it stands for. The paths are under `src/agent_env/`.

| Code | Model action |
| --- | --- |
| `a2a_agent/conversation_store.py:add_a2a_task` | `Add`, `AddRefused`, used by `StepRecordsTurn` and `PeerRecordsMessage` |
| `a2a_agent/conversation_store.py:complete_a2a_task` | `Complete`, used by `StepRecordsReply` and `PeerReplies` |
| `a2a_agent/conversation_store.py:mark_closed`, `_end_working_tasks` | `Close` |
| `a2a_agent/conversation_store.py:reopen`, `create_conversation` | `StepOpensConversation` |
| `a2a_agent/conversation_store.py:list_pending` | the worklist `PeerReplies` reads |
| `task_step/task_steps/prompt_agent.py:PromptAgentTaskStep._converse`, from `reopen` to the `finally` that closes | every `Step*` action |
| `task_step/task_steps/prompt_agent.py:_UserSide._send_to_peer` | `StepAsksPeer`, `StepGetsAnswer`, `StepPeerEnds`, and `StepRaises` on a cancellation |
| `task/task.py:_roll_back_span` (a retry re-runs the step under the same instance id) | `StepRetried` |

The model was last confirmed against the code at the commit that last changed this directory
(`git log -1 -- tst/formal/a2a_conversation`). To list the covered changes since then, run:

```sh
git log "$(git log -1 --format=%H -- tst/formal/a2a_conversation)"..HEAD -- \
  src/agent_env/a2a_agent/conversation_store.py src/agent_env/task_step/task_steps/prompt_agent.py \
  src/agent_env/task/task.py
```

After you confirm that the model still describes a change to the covered code, re-check every line citation in the
spec and touch this guide in the same commit.

## Run the check

```sh
tst/formal/a2a_conversation/check.sh
```

The script needs Java 11 or later and `tla2tools.jar` v1.7.4 (https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).
The first run downloads the jar and checks its sha256. `TLA2TOOLS` names a local copy instead, which must match the
same sha256, and `JAVA` names the java binary when it is not on `PATH`. The script exits nonzero when any run differs
from the table above. A passing run prints 66 lines that start with `ok`, the `fixed` lines reading
`holds   39211 distinct states found`, and ends with `TLC 1.7.4; specs, configs and tlc.out in <dir>`.

To run one config with plain TLC from this directory:

```sh
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -workers 1 -metadir "$(mktemp -d)" -config fixed.cfg ConversationLifecycle.tla
```

It ends with `Model checking completed. No error has been found.` Plain TLC stops at the first invariant that breaks,
so use `check.sh` to see every invariant.

## How to read a failure

An `UNEXPECTED` line names the config, the invariant and what TLC found. Its `tlc.out`, in the directory the last line
prints, holds the shortest trace: one state per action, named by the action. Read the trace as calls in the code, using
each action's citation.

When an invariant breaks on `fixed.cfg`, replay the trace against the real code, as the tests in
`tst/unit/task_step/test_prompt_agent_conversation_close.py` do: they run the step on the local document store and
assert the stored record. If the replay produces the same record, the code has the bug. If it does not, the model has
drifted: find the action whose citation no longer matches the code and fix the model, not the invariant.

When a mutant config stops breaking its invariant, the model no longer depends on the guard that config removes. Check
that the guard is still in the code and that its action still models it.

## What the model leaves out

- Two runs racing to create the conversation. `prompt_agent` catches the `DuplicateKeyError` the unique index raises
  and reopens; a store without that index inserts a second document instead.
- A store call that fails inside the `finally`. The step logs it and keeps the original exception, and the
  conversation stays active.
- The message arrays and their index pointers (`input_message_idx`, `response_message_idx`).
- User simulators, post-turn hooks and notifications, which reach the store only through the same calls.
- `always_on`, which closes its conversation in its own `finally`.
- A process that dies and is never re-run: nothing closes its conversation, and no sweep or TTL does.
- A step without `context_id` whose process dies: the re-run opens a new conversation and leaves the killed run's
  record active (see the scope above).
- Runs that are both alive. The model runs one attempt at a time. `reopen` cancels every working task and
  `complete_a2a_task` ends the oldest one, without checking which attempt owns it. A superseded attempt that is still
  running, or a sibling step that shares the `context_id` in the same instance, can cancel or end the other's task and
  close the conversation under it. This is a known gap in the code: fencing it needs an attempt id on each A2A task.
