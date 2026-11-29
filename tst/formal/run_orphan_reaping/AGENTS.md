# AGENTS.md: model-checking how orphaned runs are reaped

How to check a change to the reconciler that fails runs whose process died, and ends their task instances, against the
TLA+ model in this directory. The repository-wide rules are in the root `AGENTS.md`.

A run has two records: its entry in the run index (`runs`, written by the runner) and its task instance
(`task_instances`, written by `Task.run`). When the process running a run dies, it never writes either again. A started
`LocalRunner` reconciles every `OWNER_SEEN_SECONDS`. It fails each in-flight `local` run whose owner is gone, and ends
that run's instance `failed` first. It does the same for an `episode` run only when the run's owner carries
`renews: true`. Only versions that renew an episode's lease write that marker. An episode recorded by an earlier version
never renews its lease, so the reconciler leaves it to its owner, as before episodes were reaped. `RunOrphanReaping.tla` models both records, the processes that run
the runs, and the reconciler. Each action is one store call (an insert, an update, a query, or one compare-and-swap read
or write) or a process that dies, stalls or comes back. TLC, the TLA+ model checker, explores every interleaving of them.
It checks four rules:

- `InstanceEndsWithItsRuns`. An instance shown `running` always has a run in flight, so once every run of an instance
  has ended, the instance has ended too. If this breaks, the explorer's instance progress never reports `done`, a client
  polling it never stops, and `agent-env task teardown` refuses the instance without `--force`. The run index spells
  statuses `QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELED`. The instance spells `running`, `completed`, `failed`,
  `cancelled`.
- `NoLiveAttemptEnded`. The reconciler never ends an instance while a live run is making its attempt on it. If this
  breaks, a working run is shown failed, and its last step's completion can no longer mark the instance `completed`
  (`record_step_complete_sync` never overwrites `failed`).
- `NoLiveRunFailed`. The reconciler never fails a run whose process was live when it last looked at the run. If this
  breaks, a live run, such as an episode a trainer plays on another host, is shown failed while it runs.
- `DeadRunsEnd`. A run whose process died is eventually terminal. Episodes recorded by an earlier version are exempt:
  they never renew their lease, so they are left to their owner, as before. If this breaks, the run shows `RUNNING` forever, and an episode's run
  group never completes.

A process counts as live when it is alive and either keeps marking its run seen or runs on the reconciler's host where
its pid shows (`Live` in the model). A process that stalls past the lease where its pid can't be seen counts as gone.
That is the lease's design, and it is a real limit: see "Live runs the reconciler can still fail" below.

## Runs and configs

`r1` and `r2` are `LocalRunner` runs of one instance, and `r2` resumes it. `r3` is an episode with an instance of its
own. `r1` runs on the reconciler's host, which sees its pid. `r2` runs on another host. `r3` runs on another host, or,
with `SharedHostname`, reports the reconciler's host name from another pid namespace, as a container on the host's
network does. `r4` is a `LocalRunner` run of another task submitted with `r1`'s instance id, on the reconciler's host.
`submit()` records the id it is given before `_run` checks which task the instance belongs to, so `r4` fails once it
starts and never plays the instance. `r5` is an episode on another host recorded by an earlier version. It never marks
its run seen and its owner has no `renews` marker. Its instance is its own. With `Stalls`, a live process can stop marking its run seen past the lease and
later mark it again.

The other constants switch the guards of the fix on or off, so a config can remove one guard and show the rule it
protects. No rule reads a switch. `DeadRunsEnd` reads which runs renew their lease, a fact about the run's version, not a
switch.

| Config | Runs | What it checks | Expected |
| --- | --- | --- | --- |
| `resume.cfg` | r1, r2 | the code, with a resumed instance | every rule holds |
| `episode.cfg` | r1, r3 | the code, with an episode on another host | every rule holds |
| `shared-host.cfg` | r1, r3 | the code, with an episode that shares the host name | every rule holds |
| `stall.cfg` | r1, r2 | the code, with processes that stall and come back | every rule but `InstanceEndsWithItsRuns` holds |
| `stall-episode.cfg` | r3 | the same for an episode | every rule but `InstanceEndsWithItsRuns` holds |
| `other-task.cfg` | r1, r4 | the code, with a run of another task submitted for r1's instance | every rule holds |
| `old-episode.cfg` | r3, r5 | the code, with an episode from an earlier version beside a current one | every rule holds |
| `prefix-resume.cfg` | r1, r2 | before the fix: only `local` runs reaped, the instance left alone | breaks `InstanceEndsWithItsRuns` |
| `prefix-episode.cfg` | r3 | before the fix, with an episode | breaks `DeadRunsEnd` |
| `run-first.cfg` | r1, r2 | the fix, but the run is failed before its instance | breaks `InstanceEndsWithItsRuns` |
| `unchecked.cfg` | r1, r2 | the fix without the check for another live run | breaks `NoLiveAttemptEnded` |
| `task-scoped.cfg` | r1, r4 | the fix checking only the other runs of the dead run's task | breaks `NoLiveAttemptEnded` |
| `unrechecked.cfg` | r3 | the fix without re-reading the run's own liveness | breaks `NoLiveRunFailed` |
| `pid-only.cfg` | r3 | the fix trusting a pid that looks gone before the lease lapses | breaks `NoLiveRunFailed` |
| `unseen.cfg` | r3 | the fix without episodes marking their run seen | breaks `NoLiveRunFailed` |
| `unmarked.cfg` | r3, r5 | the fix reaping episodes without the `renews` marker | breaks `NoLiveRunFailed` |

The stall configs leave out `InstanceEndsWithItsRuns` on purpose. A process that stalls past its lease before it
registers its instance is reaped, then registers the instance, then may die. Nothing tracks that instance any more. See
"What the model does not cover".

## When to run it

Run the check when a change touches a function in this table. Each action's comment in `RunOrphanReaping.tla` names the
file and line it stands for.

| Code | Model action |
| --- | --- |
| `runner/local_runner.py` `LocalRunner._reconcile` (the `active_runs` loop, `_reaped`, `_owner_alive`) | `Pick` |
| `runner/local_runner.py` `_reaped`, `runner/store.py` `OWNER_RENEWS` | `Reaped` |
| `runner/local_runner.py` `_owner_alive` | `OwnerGone` |
| `runner/local_runner.py` `_may_still_run`, `runner/store.py` `in_flight_runs` | `Held`, `HeldByAnother` |
| `task/store.py` `TaskInstanceStore.fail_unless_held_sync`, `_end_write`; `store/document_store/document_store.py` `compare_and_swap` | `ReadInstance`, `WriteInstance` |
| `runner/store.py` `mark_terminal`, as the reconciler calls it | `MarkFailed` |
| `runner/local_runner.py` `LocalRunner.submit`, `_run`, `_finish`, `_watch_runs` | `Submit`, `Start`, `FailBeforeRegister`, `EndRun`, `Stall`, `Renew` |
| `task/episode/run.py` `Episode._drive`, `_keep_seen`, `_record_run` (its owner and marker), `_record_ended`, `_record_seen` | `Submit`, `EndRun`, `Stall`, `Renew`, `Reaped` |
| `runner/store.py` `see`, `OWNER_SEEN_SECONDS`, `OWNER_LEASE_SECONDS` | `Renew`, `LeaseRunsOut` |
| `task/task.py` `Task._run` (its `register_task_instance` call), `task/store.py` `upsert_instance` | `Register` |
| `task/store.py` `record_step_complete_sync`, `record_task_failure_sync`, `record_task_cancelled_sync`, `_owns` | `EndInstance` |

The paths are under `src/agent_env/`.

The model was last confirmed against the code at the commit that last changed this directory
(`git log -1 -- tst/formal/run_orphan_reaping`). To list the covered changes since then, run:

```sh
git log "$(git log -1 --format=%H -- tst/formal/run_orphan_reaping)"..HEAD -- src/agent_env/runner/local_runner.py \
  src/agent_env/runner/store.py src/agent_env/task/store.py src/agent_env/task/episode/run.py \
  src/agent_env/store/document_store/document_store.py
```

After you confirm that the model still describes a change to the covered code, fix any line citation that moved and
touch this guide in the same commit.

## Run the check

```sh
tst/formal/run_orphan_reaping/check.sh                 # every config
tst/formal/run_orphan_reaping/check.sh one resume.cfg  # one run, no expectation
```

The script needs Java 11 or later. The first run downloads `tla2tools.jar` v1.7.4
(https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4) and checks its sha256. To use a jar you already have, set
`TLA2TOOLS` to its path; `JAVA` picks the java binary. Each run gets a copy of the spec and its config, and `tlc.out`,
in a fresh directory under `$TMPDIR` (or `OUT`), which the script prints. The script exits nonzero when any config
differs from its expected outcome. The whole check takes about four minutes, three of them on `stall`. A passing check prints:

```
ok          resume           holds                              8136 distinct states found
ok          episode          holds                              2828 distinct states found
ok          shared-host      holds                              2828 distinct states found
ok          stall            holds                              222709 distinct states found
ok          stall-episode    holds                              944 distinct states found
ok          other-task       holds                              1074 distinct states found
ok          old-episode      holds                              1566 distinct states found
ok          prefix-resume    violates InstanceEndsWithItsRuns   131 distinct states found
ok          prefix-episode   violates DeadRunsEnd               27 distinct states found
ok          run-first        violates InstanceEndsWithItsRuns   205 distinct states found
ok          unchecked        violates NoLiveAttemptEnded        724 distinct states found
ok          task-scoped      violates NoLiveAttemptEnded        356 distinct states found
ok          unrechecked      violates NoLiveRunFailed           121 distinct states found
ok          pid-only         violates NoLiveRunFailed           37 distinct states found
ok          unseen           violates NoLiveRunFailed           46 distinct states found
ok          unmarked         violates NoLiveRunFailed           144 distinct states found
TLC 1.7.4; configs and output in /tmp/run-orphan-reaping-tlc.XXXXXX
```

The distinct-state count of a config that holds is a drift signal. It changes only when the model or the config
changes, so a different count on an unchanged model means TLC did not check what you think. The check runs TLC with
one worker, so a config that breaks a rule always reports the same shortest counterexample.

## Read a counterexample

For a broken rule, `tlc.out` holds the shortest path to it, one state per step. Each state names the action that
produced it, such as `State 5: <Pick line ... of module RunOrphanReaping>`, and lists every variable after that action.
Read the path from the first state, name the store call each action stands for with the table, and note which
variables changed. Then write the path as numbered steps in the code's words. For `DeadRunsEnd`, TLC prints
"Temporal properties were violated" and a path that ends in a loop ("Back to state ..."): the dead run stays in flight
on every step of that loop.

The shortest paths at the commit that last changed this directory:

- `prefix-resume`: r1 is submitted, gets a worker slot and registers the instance. Its process is killed, the
  reconciler finds it gone and fails the run. The instance is still shown running with no run in flight.
- `prefix-episode`: the episode is submitted and its process is killed. Its seen mark goes past the lease, and it stays
  `RUNNING` forever because the reconciler queries only `local` runs.
- `run-first`: the path of `prefix-resume`. The instance is still running right after the run is failed.
- `unchecked`: r2 starts and registers the instance. r1, submitted for the same instance, is killed before it starts.
  Once r1's lease lapses, the reconciler finds it gone and ends the instance failed while r2 works.
- `task-scoped`: r1 starts and registers the instance. r4, of another task, is submitted for the same instance and
  killed before it starts. Once r4's lease lapses, the reconciler finds it gone, looks only for live runs of r4's task,
  and ends the instance failed while r1 works.
- `unrechecked`: the live episode stalls past its lease, and the reconciler lists it as gone. The episode marks its run
  seen again, then the reconciler finds no instance yet and fails the run anyway.
- `pid-only`: the live episode shares the reconciler's host name, so its pid looks gone. The reconciler fails it right
  after it is submitted, while its lease is fresh.
- `unseen`: the live episode's seen mark goes past the lease because it never marks it, and the reconciler fails it.
- `unmarked`: the earlier version's episode is submitted. Its seen mark goes past the lease because that version never
  marks it, and the reconciler, ignoring the missing marker, fails it while it plays.

## Tell a real bug from a modeling error

A deadlock or a TLC error is a modeling error. `Settled` covers every correct end state.

For a broken rule on a config expected to hold, check each step of the path against the code:

- Each action must be exactly one store call, or a change in a process's life. A call the code makes as two calls must
  be two actions. The one exception is named in `WriteInstance`: the re-check of `held()` and the update are one action.
- A guard the model checks must be the guard the code checks, on the same read.

If the code cannot take one of the steps, the model is wrong: fix the action and cite the code that rules the step out.
If every step maps to the code, the bug is real. Replay the path in a test that drives the real reconciler and stores,
as these do:

```sh
.venv/bin/python -m pytest tst/unit/runner/local_runner_test.py tst/unit/task/episode/run_test.py \
  -k "dead_processes_run or live_run_resumed or another_tasks_instance or keeps_marking or seen_after_the_reconciler or pid_is_not_visible or already_ended or never_renews or another_process_ended"
```

`test_a_dead_processes_run_and_its_instance_both_end_failed` replays `prefix-resume` and `prefix-episode`.
`test_an_instance_a_live_run_resumed_is_ended_only_once_that_run_ends_too` replays `unchecked`.
`test_a_dead_run_submitted_for_another_tasks_instance_leaves_that_instances_live_run_alone` replays `task-scoped`.
`test_a_run_whose_owner_marks_it_seen_after_the_reconciler_listed_it_is_left_running` replays `unrechecked`.
`test_a_run_on_this_host_name_whose_pid_is_not_visible_but_seen_lately_is_left_running` replays `pid-only`.
`test_a_live_episode_keeps_marking_its_run_seen` guards `unseen`, and checks that an episode writes the `renews` marker.
`test_a_dead_looking_episode_from_a_version_that_never_renews_its_lease_is_left_running` replays `unmarked`.
`test_an_instance_an_episode_from_a_version_that_never_renews_is_in_flight_on_is_left_running` checks the same marker in
`HeldByAnother`.
`test_an_episode_whose_run_another_process_ended_warns_once_and_plays_on` checks what an episode does once it was
reaped anyway, which the model leaves out.

Do not weaken a rule, narrow a config, or drop an action to make a run pass.

## Update the model for an intended change

1. Map each hunk of the diff to its action with the table.
2. Edit the action so it does what the new code does, one store call per action, and cite the code in its comment.
3. If the change adds or moves a guard, add a constant that removes it, a config with it off, and a line in `check.sh`
   that names the rule it must break.
4. Run `check.sh`. Each line must print `ok`. Update the expected output and the shortest paths in this guide.

## Live runs the reconciler can still fail

The reconciler cannot undo a reap. `mark_terminal` never moves a `FAILED` run, and the last step's completion never
marks a `failed` instance `completed`. The reconciler has no sign of life for a process on another host, or in another
pid namespace, other than the run's `seen` time. So it fails a live run in two cases, and the `renews` marker fixes
neither:

- The process stops renewing for longer than `OWNER_LEASE_SECONDS` (120 seconds) while it lives, for example because
  its event loop is blocked. The model's `Stalls` covers this, and `Live` counts such a process as gone, so
  `NoLiveRunFailed` holds only by that definition.
- The reconciler's clock runs ahead of the owner's by close to the lease. The model leaves clock skew out.

When it happens to an episode, its next renewal matches no in-flight run. The episode logs a warning that names the run,
stops renewing, and plays on, so training keeps its episode. Its run stays `FAILED` and its instance `failed`.

## What the model does not cover

- A lease renewed in the one round trip between the write's re-check of `held()` and its update. The reconciler then
  fails a run whose process had been past its lease a moment before. The run index and the instance are separate
  documents, so the compare-and-swap on the instance cannot see the renewal.
- A process that stalls past its lease before it registers its instance, is reaped, registers the instance, and then
  dies. The instance stays `running` with no run in flight. The stall configs leave out `InstanceEndsWithItsRuns` for
  this reason.
- The same stall when the process comes back and finishes. Its instance can end `completed` while its run record
  says `FAILED`, and nothing reconciles the two.
- Clock skew across hosts. The lease compares the reconciler's clock with the owner's `seen` time. A skew near the lease
  makes a live owner look gone, or a dead one look alive for longer. See "Live runs the reconciler can still fail".
- What an episode does after it was reaped anyway: its renewal matching nothing, and its own end writes landing on
  nothing. The episode's warning is checked by a unit test.
- Pid namespaces beyond the lease gate. A pid on a shared host name that belongs to another, live process (pid reuse,
  or another namespace) makes a dead owner look alive. That run is reaped only once that process exits.
- Runs of a runner other than `local` and `episode`. Their records name no owner, so the reconciler never fails them,
  and one in flight on an instance holds it (the reconciler logs that it leaves the dead run in flight). An episode
  without the `renews` marker holds an instance the same way. The model gives `r5` an instance of its own.
- `stop()` leaving its runs in flight on shutdown, and a cancel while a run waits for a worker slot. Both leave the
  instance alone or end the run themselves.
- A store write that keeps failing. `record_task_failure` gives up after three tries and leaves the instance running
  while the run is failed.
- Episodes of an `@local` task record their run in that namespace's local store. The model does not separate stores.
- The attempt epoch beyond "which run registered the instance last", the journal, and usage writes. They only change
  the instance's revision, which causes more compare-and-swap retries.
- Bounds: the runs each config lists, one attempt each, at most two runs per instance. `r4` appears only beside
  `r1`, never beside a resuming run.
