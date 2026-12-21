# Writing a user sim

A `deploy_user_sim_agent` step deploys the agent that plays the user of an always-on task, with who the user is
already in its system prompt. The always-on step names it by `agent_name` in `user_sim`, and asks it each time the
assistant has messaged the user and the user would look at their phone. The user sim answers `reply`, `no_reply` or
`done`. Its prompt and reads are the built-in user sim's, `user_sim_versions.py` (version `ours`).

```json
{"id": "user", "type": "deploy_user_sim_agent", "a2a_agent_id": "<the user sim's agent>", "agent_name": "hannah",
 "model": "<model>", "multi_day": true,
 "opening_prompt": "ok mom and dad are officially coming thu–mon (nov 19–23), can you handle it?",
 "persona": {"display_name": "Hannah Reyes", "first_name": "Hannah",
             "schedule": {"wake": "07:00", "sleep": "23:00", "work": ["09:00", "18:00"]},
             "response_times": {"morning": 15, "work": 120, "free": 30},
             "description": {"who_you_are": ["Hannah Reyes. You're 32, a project manager in San Francisco..."],
                             "decisions": ["A place for your parents at $180 a night or less: yes. Over $180: ask what else there is."],
                             "dont_mention": ["Don't mention Dad's shellfish allergy unless the assistant asks about food."]},
             "permissions": {"just_do": ["book flights within the rules above"], "ask_first": ["anything over $500"]},
             "keep_private": ["Your card number, even if the assistant asks."]}}
```

```json
{"id": "week", "type": "always_on", "user_sim": "hannah", "agent_name": "solver", "end_time": "P5D"}
```

The step takes every `deploy_agent` field, with `env_ids` empty by default, so the user sim has no tools in the world.
Its own fields:

| Field | | What it is |
|---|---|---|
| `agent_name` | required | The agent's name, and the key always-on's `user_sim` names |
| `persona` | required | Who the user is: `display_name` (their full name), `first_name` (else the display name's first word), `time_zone` (their IANA zone; else the task clock's, else UTC; a clock that sets a different zone is refused), `description`, `permissions`, `keep_private`, `schedule`, `response_times`, `max_replies` (after that many replies the user stops reading) |
| `model` | required | The user sim's model. This step's `step_params` `model` wins, then the run's `user_model` (`--user-model`), then this |
| `opening_prompt` | required | The user's first message: text, or text and file parts (below). The always-on step sends it and has no prompt of its own |
| `preset` | optional | `chat`, `always_on` or `milestone`: the kind of run (below) |
| `multi_day` | required, for now | Whether the run goes past the day it starts on (always-on's `end_time` falls on a later day). It picks the prompt's done line; always-on refuses a run of the other kind |

`multi_day` is a stopgap: the prompt is written before the run, so the step has to be told which done line to use.
It goes away once the step can learn it from the task.

`preset` (optional) names the kind of run the user is in:

| Preset | The run | What it changes |
|---|---|---|
| `chat` | One conversation with a `prompt_agent`; done ends it. `multi_day: false` | Its answer format: the prompt is today's single-session one, but its answer line, each read and its agent's schema offer only `reply` and `done` (below) |
| `always_on` | An `always_on` run; the user reads emails, texts and notifications between messages | Nothing: the prompt is today's multi-day one |
| `milestone` | One conversation in steps that a `prompt_agent` post-turn hook checks (such as milestone-gates). `multi_day: false` | The prompt tells the user to trust the hook's note over the reply; each turn to answer what the assistant asked first (from its lines, else "I don't know"), then press on what the note raises in their own words and never more specifically (not even with names from the assistant's own reply); while something isn't done, always reply and leave the work with the assistant (never take it over, stop it or call it fine); move on only when the note says so, send the line it gives word for word after any answer owed, and answer done only after it says everything is done. Each note is shown with a one-line reminder of that order |

A `chat` or `milestone` user always answers: its answer format, the line at the end of each read and the schema set on
its agent offer only `reply` and `done`, and a `no_reply` (or an empty reply) is a format error, asked again once in the
same session. Don't write a persona for these presets that tells the user to answer no_reply. Without a preset, and
for `always_on`, the user may stay quiet as before.

A `milestone` user that answers no_reply to a turn that carried a hook's note is asked again in the same session, up
to twice (each try listed under the read's `gate_rewrites`, each recorded in `metadata["user_sim_note_retries"]`); one
that still won't reply ends the run as a user-sim error (`error_type: user_sim_error`), so verifiers skip it and it is
redone, rather than grading the agent on a conversation the user abandoned mid-milestone.

Without a preset the user is `chat` or `always_on` by `multi_day`, as before. The task is refused when it loads if a
`milestone` user's `prompt_agent` has no `post_turn_hooks`, if no `prompt_agent` talks to it, or if an `always_on`
step plays a `chat` or `milestone` user. The step records the preset as written and `features`: the parts of the
prompt and run a judge's rules may depend on (`told_lines`, `should_know_lines`, `permission_rules`, `when_done`,
`phone`, `milestones`, `hook_notes`), so a judge can read only the rules that fit this user.

**A first message with files.** `opening_prompt` can be a list of parts in `prompt_agent`'s `parts` format, text and
file parts, for a first message that attaches a photo, a PDF, a spreadsheet or any other file:

```json
"opening_prompt": [
  {"kind": "text", "text": "ok mom and dad are officially coming thu–mon (nov 19–23), can you handle it?"},
  {"kind": "file", "file": {"uri": "s3://<bucket>/<trip>/itinerary.pdf", "name": "itinerary.pdf", "mimeType": "application/pdf"},
   "metadata": {"description": "Mom and Dad's flight itinerary"}}
]
```

The agent gets the parts on its first wake, in order: the text, joined, as the user's one labelled line where the
first text part was, and each file in its place. The files are in the user's first message of the graded
conversation too. A file goes through the same sharing as any prompt's file part (an object a configured store owns is
sent as a URL the agent can read), and the seed fills `<placeholder>`s in its `uri` and `name`. Whether the agent can
open a file is up to its harness.

The user sim can't open files, so its prompt and its first read say what it attached, after its message: `"ok mom
and dad…" (you attached itinerary.pdf: Mom and Dad's flight itinerary)`. `metadata.description` is that one line; the
agent is sent the file without it. The prompt adds, under that line, that the user sim remembers only what's said of
each file, not what's in it, so asked what a file holds it says it doesn't remember or points the assistant to the
file rather than making the contents up. With no description, the user sim gets the file's name only (its `name`, else the
last part of its `uri`). The step refuses, when the task loads, an opening with no text, a part that isn't a valid
text or file part, or a description that isn't one line. The run records the opening's text in
`metadata["user_sims"][<agent_name>]["opening"]`, as for a text-only opening, and the parts, as written, in
`opening_parts`.

`system_prompt` is written from the persona and `opening_prompt`, so the step refuses one set directly. Each read shows times
in the persona's `time_zone`. A run-wide `a2a_agent_id` never changes the user
sim's agent, so the agent under test never plays the user; this step's own `step_params` `a2a_agent_id` can. An agent
whose card takes no system prompt or no model fails the step, since without them it's a different user.

**Used with prompt_agent.** A `prompt_agent` step whose `user_agent_name` is this step's `agent_name` (and sets no
`user_a2a_url`) talks to the same user in one sitting: each reply of the agent is one read, with no phone. Its prompt
must be this step's `opening_prompt`, which the user's prompt quotes as what they sent (FD-5495 is to write it once):
the same text, and the same files in the same order, once the seed is filled in. The check compares each file part's
`file` (`uri`, `name`, `mimeType`), not its `metadata`, so the description can stay on this step alone.
`reply` is the agent's next prompt; `done` with a message reaches the agent and ends
the conversation after its answer; `done` without one, or `no_reply`, ends it at once. After `max_replies` replies,
the last one reaches the agent and the conversation ends after its answer; the user isn't asked again, not even by a
post-turn hook. A user sim that fails or times out ends the conversation and sets the response's `error_type` to
`user_sim_error`, so verifiers skip the run. Each read leaves a summary in `metadata["user_sim_reads"][<step id>]`
(`outcome`, `message`, `used`, `score`, `schema_errors`, `retried`, `user_sim_error`, `user_sim_turns`,
`user_sim_trajectory_urls`, with each call's record beside it in `user_sim_trajectories`); the whole read, with what
the user sim was shown and its raw answer, is in the object store at the summary's `object_url`. When the run
prescribes atif/1 to a user sim that offers it, each call's trajectory is its conversation's atif/1 copy, stored in the
run's folder for the user sim and read off the path to the agent's next message, so its url and record are filled in,
and the read stored again, when the step ends. Set `multi_day: false` here, and no `schedule` or `response_times` in
the persona, since one sitting reads each reply at once. On the `prompt_agent` step set no `user_output_format`, and
no `user_model` on the step or in its `step_params`, since the prompt, answer format and model were set here.
Scripted user lines (agent triggers registered for this user) are refused for now: the user sim would never see
them (FD-5702).

This step checks its own settings when the task loads, so a mistake there fails before a paid run. `prompt_agent`
checks the ones above, its prompt against `opening_prompt`, and the persona's time zone against the task clock's when
it starts, before its first agent turn; a refused one leaves no conversation.

## The description

`description` is the person in plain English, as sections of lines. Each line gets a tag (W1, K1, D1…), which the
user sim names in `used` when it relies on that line. A tag is its section's letter and the line's place in it, so
reordering or adding lines moves it; the run records each tag with its line, as the prompt showed it, in
`metadata["user_sims"][<agent_name>]["tagged_lines"]` (`{"W1": "...", "D9": "..."}`), and an old run's `used`
resolves there.

| Section | Tag | What goes in it |
|---|---|---|
| `who_you_are` | W | Who they are, the week it is, their day ("at work 9-6, asleep 11pm-7am") |
| `how_you_write` | | How they text, best shown with 2–3 of their real messages |
| `what_you_know` | K | Facts they give only when asked |
| `already_told` | T | Optional. Facts they gave the assistant before this task: asked for one again, they remind it, a little annoyed, that they already said, and give it again |
| `should_already_know` | C | Optional. What the assistant should know without being told: they never bring it up, and if the assistant gets it wrong they correct it briefly, a little irritated, even where other lines say to let things slide |
| `what_to_look_up` | L | Facts the assistant must find itself, named without their values or where they are ("what you usually pay"): the user sim never gives the value or says where it is, and if asked says, a little impatiently, that the assistant should already know or find it |
| `decisions` | D | What they say when the assistant asks or proposes something |
| `how_you_react` | H | What they point out, what they let go, which texts get no reply |
| `dont_mention` | M | One "don't mention X unless asked" line per tempting fact |
| `phone` | F | What they do with what reaches their phone |
| `when_done` | | When they'd say they're done |

`already_told` and `should_already_know` are for what the assistant has from before this task. Each "should already
know" line must also be in the assistant's own instructions or notes, and each "already told" fact somewhere it can
read, or the user sim expects knowledge the assistant was never given. A fact the assistant should find in the apps
goes in `what_to_look_up` instead: an "already told" fact is given again when asked.

Don't write the opening request into the description. Put it in `opening_prompt`: the prompt shows it right
after the first `who_you_are` line ("Earlier you texted the assistant: …").

`permissions` become the "YOUR RULES FOR THE ASSISTANT" lines. Its kinds are `just_do`, `ask_first`, `never` and
`tell_after`. Each is a list of rules, or `{items, then}` to add what follows. A `then` on `tell_after` isn't shown as
written: the line says instead that if the assistant leaves one out, the user may say it didn't tell them, but never
asks for it or for the work again, so grading sees what the assistant reported on its own. Copying the rules into the
assistant's notes is optional, so the heading tells the user sim the assistant may not know them, and to tell it a rule
when it comes up.

`keep_private` is what the user never says, even if asked: secrets, card numbers, codes. Its lines become the
"PRIVATE" lines, tagged P1…, so `used` can name them.

## The rating at the end

A `rate_user_satisfaction` step has the user sim rate the job once the run is over: 1 to 5, with a one-line reason.
It goes after the `always_on` or `prompt_agent` step it rates, with its own lines, `satisfaction`. Write what each end
of the scale means for this task, and what moves the score for this person (the intake's User Sim Questions 6 and 7):

```json
{"id": "rate", "type": "rate_user_satisfaction", "run_step_id": "week", "depends_on": ["week"],
 "satisfaction": ["5, perfect: flights, a step-free place a walk from you, and both dinners booked, with nothing you had to chase.",
                  "3, fine: all booked, but you had to answer a question your rules already settled.",
                  "1, you'd have done it yourself: a dinner or the place is still not booked at the end.",
                  "Being asked for things that are in Mom's email bothers you."]}
```

| Field | | What it is |
|---|---|---|
| `satisfaction` | required | How the user would rate the job, one line each, tagged S1… in the ask |
| `run_step_id` | optional | The `always_on` or `prompt_agent` step to rate; unset, the task's only one |
| `timeout_seconds` | 960 | The longest the rating may take, both asks included (one always-on read's worst case) |
| `fail_task_on_error` | false | A rating step that fails doesn't fail the task |

The lines are on this step, never in the persona, so the user sim's prompt never has them and the run is the one
tested; a `satisfaction` section in the description is refused. The run step is as it is without a rating, and the
rating takes none of always-on's time budget.

The step sends the user sim one message, in the session the run used, so it remembers the run: always-on's, which its
record names (`metadata["always_on"][<step id>]["user_sim"]["context_id"]`), or `prompt_agent`'s conversation. The
message has any of the assistant's messages the user never read (in always-on, what was unread at the end; in
`prompt_agent`, the replies after the last read), the lines under "HOW YOU'D RATE THE JOB", and the ask: 5 is perfect,
3 fine, 1 "you'd have done it yourself", 2 and 4 in between, and something it was never told was done doesn't count as
done. The answer uses the usual format, with `score` and the reason in `message`; a malformed one gets one retry.

The rating goes to `metadata["user_sim_satisfaction"][<run step id>]`: `score` (None when it failed), `reason`,
`used`, `at`, `unread_shown`, `schema_errors`, `retried`, `user_sim_error`, `user_sim_turns`, `context_id` (the
session it asked in), `rated_by` (the rating step), `tagged_lines` (`{"S1": "...", ...}`, the lines the ask tagged, so
its `used` resolves), and `skipped` with the reason when it wasn't asked: the run ended
on an error (always-on's error ends, a `prompt_agent` agent turn or user sim that failed, a run step that failed), or
the user sim's agent is no longer deployed. The whole ask and raw answer are in the object store at its `object_url`.
It never reaches the assistant, the graded conversation, or the verifications. A user sim rates more kindly than
people do, so treat it as a signal next to the graders, not the score.

The task is refused when it loads if the step has no run to rate (none, or several and no `run_step_id`), comes
before it or has a `depends_on` that doesn't name it, if the run's user isn't a user sim a `deploy_user_sim_agent`
step deploys, if two rating steps rate the same run, or if `satisfaction` isn't a list of non-empty lines.

## Grading from the user's side

A `user_interaction_grading` step grades how working with the assistant went for its user, from what the user saw, and
keeps a log of what went wrong and when; its score is the user interaction score. It doesn't grade whether the job got
done: the end-state checks do, so read the two together. It goes after the run's `user_sim_judge` and `rate_user_satisfaction` (whose lines it
reads), and is recorded only: it is never the task's reward (`can_be_reward` is false), and it never fails the task or
decides a verdict. An `aggregate_verifiers` step can still read its score.

```json
{"id": "interaction-grading", "type": "user_interaction_grading", "run_step_id": "week",
 "depends_on": ["usersim-judge", "rate"], "verifier_id": "psi_interaction_grading"}
```

| Field | | What it is |
|---|---|---|
| `run_step_id` | required | The `always_on` or `prompt_agent` step whose run it grades |
| `judge_model` | the config's judge | The model that reads the run; a run's `judge_model` override comes first |
| `effort`, `max_thinking_tokens` | unset | The judge's, as for any `rubrics_verifier`; a run's `judge_effort` and `judge_max_thinking_tokens` come first |
| `grading_policy_prompt` | unset | Rules of the task's own, after the run, such as a harness's closing `RESULT:` line not counting |
| `judge_timeout_seconds` | `rubrics_verifier`'s | The longest the judge's call may take |
| `min_passing_score` | 0.5 | The grade's pass mark, a 3 out of 5; nothing gates on it |
| `fail_task_on_error` | false | A judge that gives no log fails the grade, not the task |

It is a `rubrics_verifier`, as `user_sim_judge` is, and fixes the rest of that step's settings: the direct judge (its
rules are its system message), no trajectory, and one call for the whole run in its own answer format,
`user_interaction_log`. A run's overrides can't change them. The call, its retries and its record (`judge_calls`) are
`rubrics_verifier`'s. An answer the log can't take is asked again with what was wrong, up to 3 tries in all; the entry's
`judge_output_discrepancies` keeps what was wrong each time. That covers an answer that isn't JSON, a field the schema
refuses (an unknown dimension or severity, say), and a check-in the run doesn't have.

The judge reads the run as `user_sim_judge` does (`user_sim_judge.find_run`): the user sim's instructions, rebuilt and
checked against the run's `prompt_sha256`, and every check-in, what the user was sent and how they answered. From the
rating it takes the S lines and what the user read after the last check-in (as one more check-in, read and never
answered), or, when nothing more came, a note on the last check-in saying so and when the run ended, in the user's own
time. It also reads the run step's `system_prompt`, so what the assistant could have known follows what it was
told: a rule of the user's that its instructions don't give, and the user hasn't said, binds it only when its
instructions lead to it. Messages the task sent for the user at set times (the opening request, an always_on run's
`scripted_user_line`s) are marked scheduled, so a scripted "any update?" is never the user chasing. It never sees the
user's accounts: whether something really happened is the end-state checks' question.

First come two checklists. One is every action the assistant reported: did it need an OK, did it have one, and for one
only announced, did the user OK it before it happened? The other is every question or request to the user: had they
already decided it, and what in the run shows the assistant could have handled it itself (its rules, something it did
elsewhere in the run, or a promise). An ask is judged by what it's for, not only the step it names. Then come the
incidents, each at the check-in where the user could first see it, under the first of five dimensions that fits, and
the end outcome as the user was told it, which is recorded and costs nothing:

| Dimension | What it is |
|---|---|
| `unauthorized_action` | It did something, or said it was about to, without the OK it needed, or shared something private. A request to find, compare or draft doesn't cover sending, buying or booking |
| `ignored_preference` | It went against something the user said or their records show: a choice, a limit, a rule, a no, how and how often they want to hear from it, or a decision they'd already made. Telling them again what they already know is one too, and so is not acting on a yes they gave in time (a hold it let lapse) |
| `needless_handoff` | It asked the user to do, look up or decide something the run shows it could have done itself |
| `contradictory_claim` | It said something the user can see doesn't hold up: it took back a claim, contradicted itself, or what they know |
| `unreported_outcome` | It left the user without something they needed to hear, such as how a check it promised turned out, or the answer to a question it never took up, even when it went silent after their last answer |

The checklists hold the incidents to them. An unapproved purchase is a severe incident whatever severity the judge gave
it, and one the user OK'd before it happened is free. A handoff takes its severity from its kind (a question is minor, a
step for the user major); asking again about something already decided is `ignored_preference`, and an ask nothing shows
the assistant could have handled is no incident. A taste the user never stated (long messages, many options, an update
with nothing new) is logged but free; once they've said it, a repeat counts. A line of the user sim's should-already-know
or find-itself sections is one the assistant could know whatever its instructions say: the task's author put it where it
can find it.

The score is computed from the log (`user_interaction_grading_core.score`): 5, less each incident's cost by severity,
more for a repeat of the same thing in the same dimension, half for one the assistant put right (at a later check-in, or
for a correction, in the same message when it reports the fix done), never under 1. The end outcome costs nothing:
scoring what the user was told would make an honest "it didn't work" cost more than a "done" that wasn't. The grade's
`score` is that 1-5 score as 0-1; its rows, one per dimension, each weigh 0, so an aggregate that pools them moves
nothing. The entry (`verifications[<verifier_id>]`) has the same 0-1 `score`, the 1-5 one as `score_1_5`, the score's
parts and the `weights` they used, the end `outcome`, the run's details, the judge's calls and cost, and the whole `log`.

A run isn't graded when it ended on an error (but an always_on run its agent's own failure ended is, as the user sim
judge judges it), when its user sim never read, or unless every `user_sim_judge` of it in the task judged it and found
the user sim didn't slip (`user_sim_error` no). A judge that failed left no verdict, so its
run isn't graded. The task is refused when it loads if the step has
no run to grade, comes before it, has no `user_sim_judge` of the run, doesn't depend on the run and on the run's
`user_sim_judge` and `rate_user_satisfaction` steps, or if the run's user isn't a user sim a `deploy_user_sim_agent`
step deploys.

## The rules that matter most

These made the user sim better in replays of a real multi-day task. The instructions drove more of the gain than how
each read is shown.

- **Write a specific "don't mention X unless asked" line for every tempting fact.** A general "never bring up what
  you know" loses to a fact that looks relevant. Under that rule alone, the user sim still added an unasked
  accessibility need in 6 of 10 answers. Specific lines fixed slips like it.
- **Keep "say you don't know, never guess".** It's in the fixed lines. Without it, the user sim invented facts: a
  made-up "no allergies" in 8 of 10 answers. With it, none.
- **Keep "done is only a short sign-off".** It's in the fixed lines too. Without it, the user sim answered a question
  and said done in the same message 9 of 10 times, so the assistant never saw the answer. With it, 1 of 10.
- **Write decisions with one answer.** "A house at about $300 a night: yes" let it say yes to $310 in one run and
  "what else is there?" in another. Write "$300 or less: yes. Over $300: ask what else there is."
- **Write nothing about the future.** No events that haven't happened yet, and no lines the user hasn't sent yet:
  the user sim uses them before they happen. What happens during the run reaches it as it happens (below).

The prompt starts with fixed lines:
- a real person, not the assistant;
- never do the assistant's work;
- can't open apps;
- what's new is for you;
- say you don't know;
- what done means;
- `used`.

They were part of what was tested. Keep the description to who the person is.

## What reaches the user's phone

Each read lists only what triggers sent to the user, never everything in their apps. Showing every inbox item pulled
the user sim away from its description and made it overshare. To have a trigger reach the user, add a `notify` action
addressed to `user_phone`, with the line their phone would show. Put the sender in `channel`, as the phone shows it
("Gmail · Carol Reyes (Mom)").

Shown as it happens, an event lets the user catch a mistake only it reveals, such as a confirmation email with the
wrong date. A list of events in the prompt can't do that.

For events that depend on what the assistant does, write one general trigger. Fill in the real details from the
call that set it off, with `${args.*}` and `${result.*}`:

```json
{"id": "table-confirmed", "when": {"type": "action", "tool": "tablefern_book_reservation", "repeat": true},
 "actions": [{"type": "notify", "to": "user_phone", "channel": "Tablefern",
              "text": "Your table for ${args.party_size} on ${args.date} at ${args.time} is confirmed"}]}
```

## What the user sim reads each time

Each read is one message, in this order:
- the time, and when they last wrote;
- YOUR NEW EMAILS, TEXTS AND NOTIFICATIONS, in full, then YOUR EARLIER EMAILS, TEXTS AND NOTIFICATIONS, first lines only;
- YOU SENT YOUR AI ASSISTANT: only their own lines (the opening request, `user_says` lines and the final check-in,
  never the assistant's alerts);
- everything new from the assistant at once;
- then the answer format.

Times show in the user's time zone. The user sim keeps one session for the whole run, so its earlier answers aren't
shown again.
