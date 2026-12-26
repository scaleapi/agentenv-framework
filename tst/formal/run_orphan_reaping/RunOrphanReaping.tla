---------------------------- MODULE RunOrphanReaping ----------------------------
(* How a run's record in the run index and its task instance end when the process running
   the run dies, and how the reconciler a started LocalRunner runs settles them.

   r1 and r2 are LocalRunner runs of one instance: r2 resumes it, as `submit(instance_id=...)`
   does. r3 is an episode, whose instance is its own. r1's process is on the reconciler's host,
   which can see its pid. r2's is on another host. r3's is on another host too, unless
   SharedHostname: then it reports the reconciler's host name from another pid namespace, so the
   reconciler cannot see its pid. r4 is a LocalRunner run of another task submitted with r1's
   instance id, on the reconciler's host: it fails once it starts and never plays the instance.
   r5 is an episode on another host recorded by an earlier version, which never marks its run seen
   and leaves the marker that says it does out of its owner. Its instance is its own.
   With Stalls, a live process can stop marking its run seen for longer than the lease, then mark
   it again. *)
EXTENDS Naturals

CONSTANTS
    Runs,               \* the runs in play: a subset of {"r1", "r2", "r3", "r4", "r5"}
    SharedHostname,     \* r3's process shares the reconciler's host name, not its pids
    Stalls,             \* a live process can stall past the lease and come back
    ReapedRunners,      \* runner types the reconciler queries for orphans
    EndsInstance,       \* the reconciler ends a reaped run's instance
    ChecksOtherRuns,    \* ...unless another live run is in flight on it
    ChecksEveryTask,    \* ...whatever task that run names
    RechecksOwnRun,     \* ...or the run itself turns out to be live on a fresh read
    InstanceFirst,      \* ...and ends the instance before the run record
    LeaseGatesPid,      \* a pid that looks gone counts only once the lease has lapsed too
    EpisodeSeen,        \* a live episode keeps marking its run seen
    ChecksMarker        \* the reconciler fails an episode only when its owner carries the marker

Runner == [r \in Runs |-> IF r \in {"r3", "r5"} THEN "episode" ELSE "local"]
InstanceOf == [r \in Runs |-> CASE r = "r3" -> "i2" [] r = "r5" -> "i3" [] OTHER -> "i1"]
TaskOf == [r \in Runs |-> IF r = "r4" THEN "t2" ELSE "t1"]
OnOtherHost == [r \in Runs |-> r \in {"r2", "r5"} \/ (r = "r3" /\ ~SharedHostname)]
Renews == [r \in Runs |-> r # "r5"]
PidVisible == [r \in Runs |-> r \in {"r1", "r4"}]
Instances == {InstanceOf[r] : r \in Runs}

InFlight == {"QUEUED", "RUNNING"}
Terminal == {"COMPLETED", "FAILED", "CANCELED"}
RunStatusOf == [completed |-> "COMPLETED", failed |-> "FAILED", cancelled |-> "CANCELED"]

VARIABLES
    alive,          \* the run's process is alive
    stalled,        \* the live process has stopped marking its run seen, for now
    stale,          \* the run's `seen` mark is older than the lease
    owner,          \* where the run's process is in the run
    outcome,        \* how the process ends the run, once chosen
    run,            \* the run record's status ("absent" before it is inserted)
    instance,       \* the task instance's status ("none" before it is registered)
    attempt,        \* the run whose attempt the instance is (its attempt epoch)
    rev,            \* the instance's compare-and-swap counter
    reaper,         \* where the reconciler is
    target,         \* the run it is reaping
    seenRev,        \* the instance rev its compare-and-swap read
    seenStatus,     \* the instance status its compare-and-swap read
    lookedLive,     \* the target's process was live when the reconciler last looked at it
    endedLive,      \* the reconciler ended an instance whose attempt a live run is making
    reapedLive      \* the reconciler failed a run whose process was live when it last looked

vars == <<alive, stalled, stale, owner, outcome, run, instance, attempt, rev,
          reaper, target, seenRev, seenStatus, lookedLive, endedLive, reapedLive>>

Init ==
    /\ alive = [r \in Runs |-> TRUE]
    /\ stalled = [r \in Runs |-> FALSE]
    /\ stale = [r \in Runs |-> FALSE]
    /\ owner = [r \in Runs |-> "unsubmitted"]
    /\ outcome = [r \in Runs |-> "none"]
    /\ run = [r \in Runs |-> "absent"]
    /\ instance = [i \in Instances |-> "none"]
    /\ attempt = [i \in Instances |-> "none"]
    /\ rev = [i \in Instances |-> 0]
    /\ reaper = "idle"
    /\ target = "none"
    /\ seenRev = 0
    /\ seenStatus = "none"
    /\ lookedLive = FALSE
    /\ endedLive = FALSE
    /\ reapedLive = FALSE

ReaperVars == <<reaper, target, seenRev, seenStatus, lookedLive, endedLive, reapedLive>>
LeaseVars == <<alive, stalled, stale>>

\* A run the reconciler must leave alone: its process is alive, and it either keeps marking the
\* run seen or runs where the reconciler can see its pid. A process that stalls past the lease
\* where its pid can't be seen counts as gone, by design of the lease.
Live(r) == alive[r] /\ (~stalled[r] \/ PidVisible[r])

(* ---- the process running a run ---- *)

\* runner/local_runner.py:178 `insert_run` (QUEUED); task/episode/run.py:427 `_record_run` (RUNNING)
Submit(r) ==
    /\ owner[r] = "unsubmitted"
    /\ run' = [run EXCEPT ![r] = IF Runner[r] = "local" THEN "QUEUED" ELSE "RUNNING"]
    /\ owner' = [owner EXCEPT ![r] = IF Runner[r] = "local" THEN "queued" ELSE "started"]
    /\ UNCHANGED <<LeaseVars, outcome, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

\* runner/local_runner.py:215 `set_running`
Start(r) ==
    /\ alive[r] /\ owner[r] = "queued"
    /\ run' = [run EXCEPT ![r] = IF @ = "QUEUED" THEN "RUNNING" ELSE @]
    /\ owner' = [owner EXCEPT ![r] = "started"]
    /\ UNCHANGED <<LeaseVars, outcome, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

\* runner/local_runner.py:220, 224 then 259: a run of the wrong version, or of a missing task,
\* fails before Task.run registers the instance
FailBeforeRegister(r) ==
    /\ alive[r] /\ owner[r] = "started" /\ Runner[r] = "local"
    /\ run' = [run EXCEPT ![r] = IF @ \in InFlight THEN "FAILED" ELSE @]
    /\ owner' = [owner EXCEPT ![r] = "done"]
    /\ UNCHANGED <<LeaseVars, outcome, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

\* task/task.py:599 `register_task_instance`: task/store.py:459 inserts the instance, or
\* task/store.py:466-473 re-registers it and bumps its attempt epoch
Register(r) ==
    /\ alive[r] /\ owner[r] = "started" /\ TaskOf[r] = "t1"
    /\ instance' = [instance EXCEPT ![InstanceOf[r]] = "running"]
    /\ attempt' = [attempt EXCEPT ![InstanceOf[r]] = r]
    /\ rev' = [rev EXCEPT ![InstanceOf[r]] = @ + 1]
    /\ owner' = [owner EXCEPT ![r] = "working"]
    /\ UNCHANGED <<LeaseVars, outcome, run>>
    /\ UNCHANGED ReaperVars

\* task/store.py:843-844 the last step's completion; task/store.py:874 `record_task_failure_sync`;
\* task/store.py:899 `record_task_cancelled_sync`; each fenced by the attempt epoch (`_owns`, task/store.py:356)
EndInstance(r) ==
    /\ alive[r] /\ owner[r] = "working"
    /\ \E o \in {"completed", "failed", "cancelled"}:
        LET i == InstanceOf[r]
            lands == /\ attempt[i] = r
                     /\ instance[i] # "completed"
                     /\ (o = "completed" => instance[i] \notin {"failed", "cancelled"})
        IN /\ outcome' = [outcome EXCEPT ![r] = o]
           /\ instance' = IF lands THEN [instance EXCEPT ![i] = o] ELSE instance
           /\ rev' = IF lands THEN [rev EXCEPT ![i] = @ + 1] ELSE rev
    /\ owner' = [owner EXCEPT ![r] = "ending"]
    /\ UNCHANGED <<LeaseVars, run, attempt>>
    /\ UNCHANGED ReaperVars

\* runner/local_runner.py:287 `_finish`, runner/local_runner.py:255 (cancelled);
\* task/episode/run.py:435 `_record_ended`
EndRun(r) ==
    /\ alive[r] /\ owner[r] = "ending"
    /\ run' = [run EXCEPT ![r] = IF @ \in InFlight THEN RunStatusOf[outcome[r]] ELSE @]
    /\ owner' = [owner EXCEPT ![r] = "done"]
    /\ UNCHANGED <<LeaseVars, outcome, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

\* the process is killed at any point after it submitted the run
Crash(r) ==
    /\ alive[r] /\ owner[r] \notin {"unsubmitted", "done"}
    /\ alive' = [alive EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<stalled, stale, owner, outcome, run, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

\* A live LocalRunner marks its runs seen (runner/local_runner.py:84-85), and a live episode its
\* own (task/episode/run.py:268, 302), every OWNER_SEEN_SECONDS (runner/store.py:116 `see`, a
\* no-op on a terminal run). A process that dies, never marks, or stalls stops renewing it, and
\* its lease (runner/store.py:25) runs out.
Heartbeats(r) == Runner[r] = "local" \/ (EpisodeSeen /\ Renews[r])

Stall(r) ==
    /\ Stalls /\ alive[r] /\ ~stalled[r] /\ Heartbeats(r) /\ run[r] \in InFlight
    /\ stalled' = [stalled EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<alive, stale, owner, outcome, run, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

Renew(r) ==
    /\ alive[r] /\ stalled[r] /\ run[r] \in InFlight
    /\ stalled' = [stalled EXCEPT ![r] = FALSE]
    /\ stale' = [stale EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<alive, owner, outcome, run, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

LeaseRunsOut(r) ==
    /\ run[r] \in InFlight /\ ~stale[r]
    /\ (~alive[r] \/ ~Heartbeats(r) \/ stalled[r])
    /\ stale' = [stale EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<alive, stalled, owner, outcome, run, instance, attempt, rev>>
    /\ UNCHANGED ReaperVars

(* ---- the reconciler ---- *)

\* runner/local_runner.py:339-358 `_owner_alive`, negated: a fresh lease keeps an owner alive, and
\* on this host so does a pid it can see
PidGone(r) == OnOtherHost[r] \/ ~(alive[r] /\ PidVisible[r])
OwnerGone(r) ==
    IF LeaseGatesPid THEN stale[r] /\ PidGone(r)
    ELSE IF OnOtherHost[r] THEN stale[r] ELSE PidGone(r)

\* runner/local_runner.py:330 `_reaped`: the runner types the reconciler queries, and of
\* episodes only those whose owner carries the marker (task/episode/run.py:430)
Reaped(r) ==
    /\ Runner[r] \in ReapedRunners
    /\ (Runner[r] # "episode" \/ Renews[r] \/ ~ChecksMarker)

\* runner/local_runner.py:313-327 `_may_still_run`, on a fresh read of the run index
\* (runner/store.py:96 `in_flight_runs`): the run has ended or its owner is alive after all, or
\* another run in flight on the instance may still be running
HeldByAnother(r) ==
    \E o \in Runs: /\ o # r /\ InstanceOf[o] = InstanceOf[r] /\ run[o] \in InFlight
                  /\ (~OwnerGone(o) \/ ~Reaped(o))
                  /\ (ChecksEveryTask \/ TaskOf[o] = TaskOf[r])
Held(r) ==
    \/ RechecksOwnRun /\ (run[r] \notin InFlight \/ ~OwnerGone(r))
    \/ ChecksOtherRuns /\ HeldByAnother(r)

\* runner/local_runner.py:96-97 `active_runs` per reaped runner type, then `_owner_alive`
Pick(r) ==
    /\ reaper = "idle"
    /\ run[r] \in InFlight /\ Reaped(r) /\ OwnerGone(r)
    /\ target' = r
    /\ reaper' = IF EndsInstance /\ InstanceFirst THEN "read" ELSE "mark"
    /\ lookedLive' = Live(r)
    /\ UNCHANGED <<seenRev, seenStatus, endedLive, reapedLive>>
    /\ UNCHANGED <<LeaseVars, owner, outcome, run, instance, attempt, rev>>

\* runner/local_runner.py:99 `fail_unless_held_sync`: task/store.py:952 asks `held()` first, then
\* store/document_store/document_store.py:605 `compare_and_swap` reads the instance. With no
\* instance there is nothing to end, and that first answer decides.
ReadInstance ==
    /\ reaper = "read"
    /\ LET i == InstanceOf[target] IN
        /\ seenRev' = rev[i]
        /\ seenStatus' = instance[i]
        /\ IF instance[i] = "none"
           THEN /\ reaper' = IF Held(target) \/ ~InstanceFirst THEN "idle" ELSE "mark"
                /\ lookedLive' = Live(target)
           ELSE /\ reaper' = "write"
                /\ UNCHANGED lookedLive
    /\ UNCHANGED <<target, endedLive, reapedLive>>
    /\ UNCHANGED <<LeaseVars, owner, outcome, run, instance, attempt, rev>>

\* task/store.py:956-957 the mutate callback asks `held()` again and declines on a held or
\* ended instance, writing nothing (document_store.py:609-610); otherwise document_store.py:612
\* updates only at the rev it read, and rereads when it lost the race. runner/local_runner.py:102
\* leaves a held run in flight for a later pass. The re-check and the update are one action here:
\* a lease renewed in the round trip between them is left out (see AGENTS.md).
WriteInstance ==
    /\ reaper = "write"
    /\ LET i == InstanceOf[target]
           next == IF InstanceFirst THEN "mark" ELSE "idle"
       IN IF Held(target)
          THEN /\ reaper' = "idle"
               /\ UNCHANGED <<instance, rev, lookedLive, endedLive>>
          ELSE IF seenStatus # "running"
          THEN /\ reaper' = next
               /\ lookedLive' = Live(target)
               /\ UNCHANGED <<instance, rev, endedLive>>
          ELSE IF rev[i] # seenRev
          THEN /\ reaper' = "read"
               /\ UNCHANGED <<instance, rev, lookedLive, endedLive>>
          ELSE /\ instance' = [instance EXCEPT ![i] = "failed"]
               /\ rev' = [rev EXCEPT ![i] = @ + 1]
               /\ endedLive' = (endedLive \/ (attempt[i] # "none" /\ run[attempt[i]] \in InFlight
                                                /\ Live(attempt[i])))
               /\ lookedLive' = Live(target)
               /\ reaper' = next
    /\ UNCHANGED <<target, seenRev, seenStatus, reapedLive>>
    /\ UNCHANGED <<LeaseVars, owner, outcome, run, attempt>>

\* runner/local_runner.py:109 `fail_orphaned(ORPHANED_ERROR)`, a no-op on a waiting or terminal run
\* (runner/store.py:155)
MarkFailed ==
    /\ reaper = "mark"
    /\ run' = [run EXCEPT ![target] = IF @ \in InFlight THEN "FAILED" ELSE @]
    /\ reapedLive' = (reapedLive \/ (run[target] \in InFlight /\ lookedLive))
    /\ reaper' = IF EndsInstance /\ ~InstanceFirst THEN "read" ELSE "idle"
    /\ UNCHANGED <<target, seenRev, seenStatus, lookedLive, endedLive>>
    /\ UNCHANGED <<LeaseVars, owner, outcome, instance, attempt, rev>>

\* the reconciling process dies mid-pass; the next `start()` reconciles again
ReaperRestarts ==
    /\ reaper # "idle"
    /\ reaper' = "idle"
    /\ UNCHANGED <<target, seenRev, seenStatus, lookedLive, endedLive, reapedLive>>
    /\ UNCHANGED <<LeaseVars, owner, outcome, run, instance, attempt, rev>>

Settled ==
    /\ reaper = "idle"
    /\ \A r \in Runs: owner[r] = "done" \/ ~alive[r]
    /\ UNCHANGED vars

OwnerStep(r) == Submit(r) \/ Start(r) \/ FailBeforeRegister(r) \/ Register(r) \/ EndInstance(r) \/ EndRun(r)

Next ==
    \/ \E r \in Runs: OwnerStep(r) \/ Crash(r) \/ Stall(r) \/ Renew(r) \/ LeaseRunsOut(r) \/ Pick(r)
    \/ ReadInstance \/ WriteInstance \/ MarkFailed \/ ReaperRestarts \/ Settled

\* A live process eventually finishes its run or dies; a lease eventually runs out; the
\* reconciler, every OWNER_SEEN_SECONDS, eventually takes each step it can, and a pass that keeps
\* getting cut short by restarts eventually finishes.
Fairness ==
    /\ \A r \in Runs: WF_vars(OwnerStep(r)) /\ WF_vars(LeaseRunsOut(r)) /\ WF_vars(Pick(r))
    /\ SF_vars(ReadInstance) /\ SF_vars(WriteInstance) /\ SF_vars(MarkFailed)

Spec == Init /\ [][Next]_vars /\ Fairness

(* ---- rules ---- *)

\* An instance shown running always has a run in flight: once its runs have all ended, the
\* instance has ended too.
InstanceEndsWithItsRuns ==
    \A i \in Instances: instance[i] = "running" =>
        \E r \in Runs: InstanceOf[r] = i /\ run[r] \in InFlight

\* The reconciler never ends an instance while a live run is making its attempt on it.
NoLiveAttemptEnded == ~endedLive

\* The reconciler never fails a run whose process was live when it last looked at the run.
NoLiveRunFailed == ~reapedLive

\* A run whose process died is eventually terminal, except an episode recorded by an earlier
\* version, which is left to its owner.
DeadRunsEnd == \A r \in Runs: Renews[r] => ((run[r] \in InFlight /\ ~alive[r]) ~> run[r] \in Terminal)

=============================================================================
