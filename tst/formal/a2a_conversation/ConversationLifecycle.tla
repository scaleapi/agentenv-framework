---- MODULE ConversationLifecycle ----
\* One prompt_agent step's A2A conversation record (src/agent_env/a2a_agent/conversation_store.py)
\* and the step that owns it (src/agent_env/task_step/task_steps/prompt_agent.py, PromptAgentTaskStep._converse),
\* with a human peer's endpoint that records its own turns through the same store.
\* It covers a step that sets context_id: only that step keeps one conversation id across the runs of an instance
\* (prompt_agent.py:511, 655-657). A step without it gets a new id on each run, so a killed run's record stays active.
\*
\* Each store writer is one action: add_a2a_task, complete_a2a_task, mark_closed and reopen each loop
\* on a `rev` compare-and-swap that rereads and recomputes on every attempt, so a lost attempt writes
\* nothing and the call takes effect at its one successful write.
EXTENDS Naturals, Sequences

CONSTANTS
    Attempts,               \* how many times the scheduler may run the step (retry_config)
    MaxTurns,               \* max_conversation_turns
    PeerMayClose,           \* how many times the human may close the conversation: 0 or 1
    Kills,                  \* how many times the process may die mid-step: 0 or 1
    LatePeerRecord,         \* the peer's endpoint may record an earlier run's message after a retry reopened
    CloseOnAnyEnd,          \* fix: the step closes its conversation in a finally
    RefuseAddWhenClosed,    \* fix: add_a2a_task appends only to an active conversation
    RecordEndState,         \* fix: complete_a2a_task records the reply's own end state
    ReopenOnReuse,          \* fix: a re-run that finds its conversation reopens it
    ReopenCancelsLeftTasks, \* fix: reopen cancels the working tasks an earlier run left
    FailOnFirstTurnRefused, \* fix: a refused first turn raises instead of ending the step with no answer
    CloseBeforeLiveEnd      \* fix: the finally closes the conversation before it awaits live_turns.end()

VARIABLES
    status,             \* the conversation document's status: "none" before it exists
    tasks,              \* its a2a_tasks array
    pending,            \* its pending flag
    pc,                 \* where the step is
    attempt,            \* which run of the step this is
    retriesLeft,        \* how many more times the scheduler may retry the step
    killsLeft,          \* how many more times the process may die
    turn,               \* the step's turn number
    agentReply,         \* how the agent's last reply ended: "completed" or "failed"
    raised,             \* this run of the step ended by an exception
    recordedThisRun,    \* this run of the step recorded a turn
    messageToPeer,      \* a message the step sent the human peer that its endpoint has not recorded yet
    peerClosesLeft,     \* how many more times the human may close the conversation
    closedByPeer,       \* the peer closed the conversation during this run of the step
    addedWhileClosed,   \* a task was appended to a closed conversation
    ownTurnRefused,     \* the store refused a turn of the step that nobody else had closed
    wrongTaskCompleted  \* the step's reply ended a task other than its own turn's

vars == <<status, tasks, pending, pc, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
          messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

NoMessage == [attempt |-> 0, turn |-> 0]

NewTask(kind, from) == [kind |-> kind, from |-> from, state |-> "working", reply |-> "none"]

CancelWorking(ts) ==
    [i \in DOMAIN ts |-> IF ts[i].state = "working" THEN [ts[i] EXCEPT !.state = "canceled"] ELSE ts[i]]

OldestWorking ==
    IF \E i \in DOMAIN tasks : tasks[i].state = "working"
    THEN CHOOSE i \in DOMAIN tasks : tasks[i].state = "working" /\ \A j \in 1..(i - 1) : tasks[j].state # "working"
    ELSE 0

\* add_a2a_task (conversation_store.py:122-171). Refused leaves the record as it was.
AddRefused == RefuseAddWhenClosed /\ status # "active"
Add(kind, from) ==
    /\ tasks' = Append(tasks, NewTask(kind, from))
    /\ pending' = TRUE
    /\ addedWhileClosed' = (addedWhileClosed \/ status # "active")

\* complete_a2a_task (conversation_store.py:174-264): ends the oldest working task, whoever it belongs to.
Complete(replyEnd) ==
    /\ tasks' = IF OldestWorking = 0 THEN tasks
                ELSE [tasks EXCEPT ![OldestWorking].state = IF RecordEndState THEN replyEnd ELSE "completed",
                                   ![OldestWorking].reply = replyEnd]
    /\ pending' = FALSE

\* The oldest working task is not the step's task for this turn.
EndsOtherTask ==
    /\ OldestWorking # 0
    /\ \/ tasks[OldestWorking].kind # "agent_turn"
       \/ tasks[OldestWorking].from # [attempt |-> attempt, turn |-> turn]

\* mark_closed (conversation_store.py:362-364, through _end_working_tasks at 314-359).
Close ==
    /\ status' = "closed"
    /\ tasks' = CancelWorking(tasks)
    /\ pending' = FALSE

FinallyStart == IF CloseBeforeLiveEnd THEN "closing_read" ELSE "ending_live"

FinallyExit(hasRaised) == IF hasRaised THEN "ended" ELSE "after_loop"

Init ==
    /\ status = "none"
    /\ tasks = <<>>
    /\ pending = FALSE
    /\ pc = "start"
    /\ attempt = 1
    /\ retriesLeft = Attempts - 1
    /\ killsLeft = Kills
    /\ turn = 1
    /\ agentReply = "none"
    /\ raised = FALSE
    /\ recordedThisRun = FALSE
    /\ messageToPeer = NoMessage
    /\ peerClosesLeft = PeerMayClose
    /\ closedByPeer = FALSE
    /\ addedWhileClosed = FALSE
    /\ ownTurnRefused = FALSE
    /\ wrongTaskCompleted = FALSE

\* reopen, else create_conversation (prompt_agent.py:707-718; conversation_store.py:367-370, 60-95).
StepOpensConversation ==
    /\ pc = "start"
    /\ IF status = "none"
         THEN /\ status' = "active" /\ tasks' = <<>> /\ pending' = FALSE
       ELSE IF ReopenOnReuse
         THEN /\ status' = "active" /\ pending' = FALSE
              /\ tasks' = IF ReopenCancelsLeftTasks THEN CancelWorking(tasks) ELSE tasks
       ELSE UNCHANGED <<status, tasks, pending>>
    /\ pc' = "turn"
    /\ turn' = 1
    /\ raised' = FALSE
    /\ recordedThisRun' = FALSE
    /\ closedByPeer' = FALSE
    /\ UNCHANGED <<attempt, retriesLeft, killsLeft, agentReply, messageToPeer, peerClosesLeft, addedWhileClosed,
                   ownTurnRefused, wrongTaskCompleted>>

\* record_turn, run by send_and_wait just before the message goes out; a refusal raises _ConversationClosed, which
\* fails the step on the first turn and ends the loop on a later one (prompt_agent.py:735-754, 758-771).
StepRecordsTurn ==
    /\ pc = "turn"
    /\ IF AddRefused
         THEN /\ raised' = (FailOnFirstTurnRefused /\ turn = 1)
              /\ pc' = IF CloseOnAnyEnd THEN FinallyStart ELSE IF raised' THEN "ended" ELSE "after_loop"
              /\ ownTurnRefused' = (ownTurnRefused \/ ~closedByPeer)
              /\ UNCHANGED <<tasks, pending, addedWhileClosed, recordedThisRun>>
         ELSE /\ Add("agent_turn", [attempt |-> attempt, turn |-> turn])
              /\ pc' = "waiting"
              /\ recordedThisRun' = TRUE
              /\ UNCHANGED <<raised, ownTurnRefused>>
    /\ UNCHANGED <<status, attempt, retriesLeft, killsLeft, turn, agentReply, messageToPeer, peerClosesLeft,
                   closedByPeer, wrongTaskCompleted>>

\* send_and_wait returns the agent's terminal task (prompt_agent.py:758-777).
AgentReplies(end) ==
    /\ pc = "waiting"
    /\ agentReply' = end
    /\ pc' = "replied"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

LoopExit == IF CloseOnAnyEnd THEN FinallyStart ELSE "after_loop"

\* complete_a2a_task for the agent's reply, then the failed / last-turn breaks (prompt_agent.py:784-790, 823-831).
StepRecordsReply ==
    /\ pc = "replied"
    /\ Complete(agentReply)
    /\ wrongTaskCompleted' = (wrongTaskCompleted \/ EndsOtherTask)
    /\ pc' = IF agentReply = "failed" THEN "close_now"
             ELSE IF turn = MaxTurns THEN LoopExit
             ELSE "check"
    /\ UNCHANGED <<status, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused>>

\* mark_closed where the loop ends the conversation itself (prompt_agent.py:824, 860, 871).
StepEndsConversation ==
    /\ pc = "close_now"
    /\ Close
    /\ pc' = LoopExit
    /\ UNCHANGED <<attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* get_conversation: someone else may have closed it (prompt_agent.py:833-836).
StepChecksActive ==
    /\ pc = "check"
    /\ pc' = IF status # "active" THEN LoopExit ELSE "asking"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* _UserSide._send_to_peer: message/send to the human peer (prompt_agent.py:854, 1422-1440).
StepAsksPeer ==
    /\ pc = "asking"
    /\ messageToPeer' = [attempt |-> attempt, turn |-> turn]
    /\ pc' = "awaiting_peer"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* The peer's task is the step's open ask; its state reaches the step through the peer's tasks/get.
PeerTaskEnded(end) ==
    \E i \in DOMAIN tasks : /\ tasks[i].kind = "peer_turn" /\ tasks[i].state = end
                           /\ tasks[i].from = [attempt |-> attempt, turn |-> turn]

\* The peer answered: the conversation goes on (prompt_agent.py:1459-1460, 867).
StepGetsAnswer ==
    /\ pc = "awaiting_peer"
    /\ PeerTaskEnded("completed")
    /\ turn' = turn + 1
    /\ pc' = "turn"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* The peer's task ended otherwise, or the step's wait for it ran out: {"end": ...}
\* (prompt_agent.py:1444-1457, 855-861).
StepPeerEnds ==
    /\ pc = "awaiting_peer"
    /\ pc' = "close_now"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* Anything in the step raises: a TimeoutError or AgentUnreachableError from the agent's poll, a cancellation,
\* a failed trajectory join or trigger-state write (prompt_agent.py:772-774, 1441-1443, 887-890).
StepRaises ==
    /\ pc \in {"turn", "waiting", "replied", "check", "asking", "awaiting_peer", "after_loop"}
    /\ raised' = TRUE
    /\ pc' = IF CloseOnAnyEnd /\ pc # "after_loop" THEN FinallyStart ELSE "ended"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* The process dies mid-step, so no finally runs, and a later run under the same instance id runs the step again
\* and reopens the same conversation, which holds only for a step that sets context_id.
\* reopen's docstring names this case (conversation_store.py:368-369).
StepKilled ==
    /\ pc \in {"turn", "waiting", "replied", "close_now", "check", "asking", "awaiting_peer", "after_loop",
               "closing_read", "closing_write", "ending_live"}
    /\ killsLeft > 0
    /\ killsLeft' = killsLeft - 1
    /\ attempt' = attempt + 1
    /\ pc' = "start"
    /\ UNCHANGED <<status, tasks, pending, retriesLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* Joining the trajectory copies and saving trigger state, after the loop (prompt_agent.py:887-890).
StepFinishesLoop ==
    /\ pc = "after_loop"
    /\ pc' = IF CloseOnAnyEnd THEN "ended" ELSE "closing_read"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

CloseDone ==
    IF ~CloseOnAnyEnd THEN "ended" ELSE IF CloseBeforeLiveEnd THEN "ending_live" ELSE FinallyExit(raised)

\* get_conversation, then mark_closed if still active (prompt_agent.py:878-881).
StepReadsForClose ==
    /\ pc = "closing_read"
    /\ pc' = IF status = "active" THEN "closing_write"
             ELSE CloseDone
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

StepClosesAtEnd ==
    /\ pc = "closing_write"
    /\ Close
    /\ pc' = CloseDone
    /\ UNCHANGED <<attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* await live_turns.end() (prompt_agent.py:885-886), which ends or is cancelled; a cancellation leaves the finally
\* there and skips whatever of it comes after.
StepEndsLiveTurns ==
    /\ pc = "ending_live"
    /\ pc' = IF CloseBeforeLiveEnd THEN FinallyExit(raised) ELSE "closing_read"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

StepCancelledEndingLiveTurns ==
    /\ pc = "ending_live"
    /\ raised' = TRUE
    /\ pc' = "ended"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* A failed step with retries left is run again under the same instance id (task.py:_roll_back_span).
StepRetried ==
    /\ pc = "ended"
    /\ raised
    /\ retriesLeft > 0
    /\ retriesLeft' = retriesLeft - 1
    /\ attempt' = attempt + 1
    /\ pc' = "start"
    /\ UNCHANGED <<status, tasks, pending, killsLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

StepFinished ==
    /\ pc = "ended"
    /\ ~(raised /\ retriesLeft > 0)
    /\ pc' = "done"
    /\ UNCHANGED <<status, tasks, pending, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

\* The peer's endpoint records the step's message as its own task, possibly after the step stopped waiting.
PeerRecordsMessage ==
    /\ messageToPeer # NoMessage
    /\ LatePeerRecord \/ messageToPeer.attempt = attempt
    /\ messageToPeer' = NoMessage
    /\ IF AddRefused
         THEN UNCHANGED <<tasks, pending, addedWhileClosed>>
         ELSE Add("peer_turn", messageToPeer)
    /\ UNCHANGED <<status, pc, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   peerClosesLeft, closedByPeer, ownTurnRefused, wrongTaskCompleted>>

\* The human answers a conversation the worklist (list_pending, conversation_store.py:373-383) shows.
PeerReplies ==
    /\ status = "active"
    /\ pending
    /\ \E i \in DOMAIN tasks : tasks[i].kind = "peer_turn" /\ tasks[i].state = "working"
    /\ Complete("completed")
    /\ UNCHANGED <<status, pc, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun,
                   messageToPeer, peerClosesLeft, closedByPeer, addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

PeerCloses ==
    /\ status = "active"
    /\ peerClosesLeft > 0
    /\ Close
    /\ peerClosesLeft' = peerClosesLeft - 1
    /\ closedByPeer' = TRUE
    /\ UNCHANGED <<pc, attempt, retriesLeft, killsLeft, turn, agentReply, raised, recordedThisRun, messageToPeer,
                   addedWhileClosed, ownTurnRefused, wrongTaskCompleted>>

Done == pc = "done" /\ UNCHANGED vars

Next ==
    \/ StepOpensConversation \/ StepRecordsTurn \/ AgentReplies("completed") \/ AgentReplies("failed")
    \/ StepRecordsReply \/ StepEndsConversation \/ StepChecksActive \/ StepAsksPeer \/ StepGetsAnswer
    \/ StepPeerEnds \/ StepRaises \/ StepKilled \/ StepFinishesLoop \/ StepReadsForClose \/ StepClosesAtEnd
    \/ StepEndsLiveTurns \/ StepCancelledEndingLiveTurns \/ StepRetried \/ StepFinished
    \/ PeerRecordsMessage \/ PeerReplies \/ PeerCloses
    \/ Done

Spec == Init /\ [][Next]_vars

\* When the step ends for any reason, its conversation is closed, so no worklist shows it as waiting.
EndedStepLeavesConversationClosed == pc \in {"ended", "done"} => status = "closed"

\* A closed conversation never gains a task.
ClosedConversationGainsNoTask == ~addedWhileClosed

\* A task recorded completed was not a failed turn.
CompletedTaskWasNotAFailedTurn ==
    \A i \in DOMAIN tasks : tasks[i].state = "completed" => tasks[i].reply # "failed"

\* The store refuses the step's turn only when someone else closed the conversation in this run.
StepTurnRefusedOnlyAfterOthersClose == ~ownTurnRefused

\* The agent's reply ends the step's task for that turn, not one an earlier run left.
ReplyEndsItsOwnTask == ~wrongTaskCompleted

\* A run of the step that sent the agent nothing does not end as a success.
StepThatSentNothingFails == (pc \in {"ended", "done"} /\ ~raised) => recordedThisRun

====
