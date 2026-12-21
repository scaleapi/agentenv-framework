/**
 * Smoke test for the review pages' logic against a fake of the review client: the inbox's two tabs and its group
 * filter, a decision sent twice, what became of the run after it, a decision someone else made first, a review the
 * caller may not decide, one that stopped waiting or was asked again, being signed out, the built-in review view, and
 * replies to asks.
 *
 * Runner: npm run test:smoke
 */
import type { Ask, DecisionRequest, ReviewFile, ReviewPacket } from './review-api';
import { FakeReviewApi } from './review-api.fake';
import { REVIEW_DEFAULT_VIEW, coerceValue, fieldFor, reviewDefaultView } from './review-default-view';
import {
  ago,
  askedWho,
  collectedUniverses,
  continueLine,
  decidable,
  decisionKey,
  earlierAttempts,
  earlierRounds,
  earlierVersions,
  editablePaths,
  due,
  groupsOf,
  heldByPacket,
  newDecisionId,
  roundOf,
  sandboxesHeld,
  staticHtml,
  statusAfter,
  viewPath,
  who,
} from './review-model';
import { validateTree } from './view-schema';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const file = (path: string, object_url: string, earlier: string | null = null): ReviewFile => ({
  step_id: 'collect',
  path,
  object_url,
  content_type: path.endsWith('.md') ? 'text/markdown' : 'application/json',
  artifact: null,
  earlier: earlier ? { object_url: earlier, content_type: 'text/markdown', artifact: null } : null,
  earlier_edit: null,
});

const base = {
  label: 'Review the draft report',
  instructions: 'Check it.',
  state: 'awaiting' as const,
  awaiting_at: '2026-01-01T10:00:00Z',
  deadline: '2026-01-01T16:00:00Z',
  attempt_epoch: 0,
  task_version: 1,
  verdict: null,
  decided_by: null,
  decided_at: null,
  may_decide: true,
  review_url: null,
  verdicts: ['approve', 'revise', 'reject'],
  files: [file('report.md', 'mem://2/report.md', 'mem://1/report.md'), file('review/view.json', 'mem://2/view.json')],
  view: null,
  run: null,
  sandboxes: [],
  decision: null,
  earlier_decisions: [],
  earlier_rounds: [],
  form_schema: null,
};
const mine: ReviewPacket = {
  ...base,
  instance_id: 'run-7',
  step_id: 'review',
  run_id: 'run-7',
  task_id: 'draft',
  assigned_reviewers: ['local'],
  assigned_groups: [],
  run: { run_id: 'run-7', runner: 'local', status: 'WAITING' },
  sandboxes: [{ sandbox_id: 'sbx-1', sandbox_type: 'local', slot: 'sandbox' }],
  form_schema: {
    type: 'object',
    properties: {
      score: { type: 'integer', title: 'Score', enum: [1, 2, 3, 4, 5] },
      follow_up: { type: 'boolean', default: false },
      tags: { type: 'array', items: { enum: ['accurate', 'short'] } },
      notes: { type: 'string', maxLength: 2000 },
      'not a name!': { type: 'string' },
    },
  },
};
const legal: ReviewPacket = {
  ...base,
  instance_id: 'run-9',
  step_id: 'sign-off',
  run_id: 'run-9',
  task_id: 'contracts',
  assigned_reviewers: [],
  assigned_groups: ['legal'],
};
const team: ReviewPacket = { ...legal, instance_id: 'run-3', step_id: 'check', run_id: 'run-3', assigned_groups: ['reviewers'], view: './review/view.json' };
const open: ReviewPacket = { ...legal, instance_id: 'run-5', step_id: 'any', run_id: 'run-5', assigned_groups: [] };
const asks: Ask[] = [
  { ask_id: 'ask-1', instance_id: 'run-7', run_id: 'run-7', task_id: 'draft', context_id: 'c1', text: 'Which region?', parts: [], asked_at: '2026-01-01T10:00:00Z', state: 'working' },
];
const ME = { id: 'local' };

async function main() {
  const api = new FakeReviewApi([mine, legal, team, open], asks);

  // The inbox: "Assigned to me" lists what names the caller or a group of theirs; "All I can decide" adds what names
  // nobody; neither lists what names others.
  const all = (await api.listReviews({})).items;
  const toMe = (await api.listReviews({ assigned_to_me: true })).items;
  const canDecide = decidable(all);
  const byGroup = (await api.listReviews({ group: 'legal' })).items;
  assert(all.length === 4 && byGroup.length === 1, 'the inbox lists every waiting review and filters by group');
  assert(toMe.map(r => r.instance_id).sort().join() === 'run-3,run-7', '"Assigned to me" is what names the caller or one of their groups');
  assert(canDecide.map(r => r.instance_id).sort().join() === 'run-3,run-5,run-7', '"All I can decide" adds what names nobody, and leaves out what names others');
  assert(groupsOf(all, { groups: ['reviewers', 'ops'] }).join(',') === 'legal,ops,reviewers', "the group filter offers the caller's groups and every group asked");
  const now = Date.parse('2026-01-01T12:30:00Z');
  assert(ago(mine.awaiting_at, now) === '2 h 30 min ago', 'since when');
  assert(due(mine.deadline, now).text === 'in 3 h 30 min' && !due(mine.deadline, now).overdue, 'the deadline');
  assert(due('2026-01-01T12:00:00Z', now).overdue, 'an overdue review');
  assert(askedWho(legal) === 'group legal' && askedWho(mine) === 'local', 'who is asked');
  assert(sandboxesHeld(mine) === 'holds 1 sandbox' && sandboxesHeld(legal) === 'holds no sandboxes', 'whether the run still holds sandboxes');
  assert(who('local', ME) === 'local (you)' && who('reviewer-2', ME) === 'reviewer-2', 'the caller is labelled as you, anyone else by name');

  // A decision sent twice with one decision_id records once, and each answer says what became of the run.
  const id = newDecisionId();
  assert(id.length >= 32 && id !== newDecisionId(), 'each form gets its own decision id');
  const request: DecisionRequest = {
    decision_id: id,
    verdict: 'approve',
    comment: 'ok',
    values: { score: 4 },
    edits: { 'report.md': { text: '# v3' } },
    via: 'page',
    attempt_epoch: 0,
  };
  api.continueState = 'pending';
  const first = statusAfter(await api.submitDecision('run-7', 'review', request), ME);
  const again = statusAfter(await api.submitDecision('run-7', 'review', request), ME);
  assert(first.kind === 'recorded' && !first.repeated, 'the first send records the decision');
  assert(again.kind === 'recorded' && again.repeated && again.decision.decision_id === id, 'a repeat returns the decision recorded, not a second one');
  const pending = first.kind === 'recorded' ? continueLine(first.continued) : null;
  const started = again.kind === 'recorded' ? continueLine(again.continued) : null;
  assert(pending?.state === 'pending' && pending.retry && pending.detail.includes('the queue is down'), 'a continue that failed is pending, says why, and offers a retry');
  assert(started?.state === 'started' && !started.retry, 'sending the same decision again starts the run');
  assert(continueLine({ run_id: 'r', state: 'in_process', error: null })?.title.includes('own process'), 'a run whose review waits in its own process reads the decision there');
  assert(continueLine({ run_id: 'r', state: 'not_started', error: null })?.title === 'No run was started', 'a run not started says so');
  const packet = (await api.getReview('run-7', 'review'))!;
  assert(heldByPacket(packet, id, null, ME) === null, "the page's own decision does not hold its form");
  assert(packet.decision?.decided_by === 'local' && packet.decision.via === 'page', 'the recorded decision says who and by which route');

  // Decided by someone else while the page was open.
  api.decideElsewhere('run-3', 'check', 'reviewer-2');
  const elsewhere = heldByPacket((await api.getReview('run-3', 'check'))!, newDecisionId(), null, ME);
  assert(elsewhere?.kind === 'held' && elsewhere.title === 'Decided by reviewer-2 while you were reading', 'a decision made elsewhere holds the form and names who');
  const decidedElsewhere = (await api.getReview('run-3', 'check'))!;
  const before = heldByPacket(decidedElsewhere, newDecisionId(), decisionKey(decidedElsewhere.decision), ME);
  assert(
    before?.kind === 'held' && before.title === 'Decided by reviewer-2' && before.detail.includes('before you opened'),
    'a decision made before the page opened says so, not that it happened while reading',
  );
  const anonymous = { ...decidedElsewhere, decision: { ...decidedElsewhere.decision!, decision_id: null } };
  const unnamed = heldByPacket(anonymous, newDecisionId(), null, ME);
  assert(unnamed?.kind === 'held' && unnamed.title.endsWith('while you were reading'),
    'a decision sent with no decision_id while the page was open is not taken for one made before it opened');
  const late = statusAfter(await api.submitDecision('run-3', 'check', { ...request, decision_id: newDecisionId() }), ME);
  assert(late.kind === 'held' && late.title.startsWith('Decided by reviewer-2'), 'sending anyway is refused, naming who decided');
  const byMe = heldByPacket((await api.getReview('run-7', 'review'))!, newDecisionId(), null, ME);
  assert(byMe?.kind === 'held' && byMe.title.startsWith('Decided by local (you)'), 'a decision the caller made on another page is labelled as theirs');

  // Not allowed, no longer waiting, timed out, asked again.
  const notMine = heldByPacket((await api.getReview('run-9', 'sign-off'))!, newDecisionId(), null, ME);
  assert(notMine?.kind === 'held' && notMine.title === 'You are not asked to decide this review' && notMine.detail.includes('group legal'),
    'a review the caller may not decide holds the form at once, saying whom it asks');
  const refused = statusAfter(await api.submitDecision('run-9', 'sign-off', { ...request, decision_id: newDecisionId() }), ME);
  assert(refused.kind === 'held' && refused.title === 'You are not asked to decide this review', 'and its refusal (403) says the same');
  api.cancel('run-9', 'sign-off');
  assert((await api.listReviews({ state: 'done' })).items.map(r => r.instance_id).sort().join() === 'run-3,run-7,run-9',
    'done lists decided and canceled reviews only');
  assert((await api.listReviews({ state: 'all' })).items.length === 4, 'all includes waiting and finished reviews');
  const canceled = (await api.getReview('run-9', 'sign-off'))!;
  assert(canceled.state === 'canceled', 'the fake uses the server spelling of canceled');
  for (const state of ['canceled', 'cancelled'] as const) {
    const packet = heldByPacket({ ...canceled, state }, id, null, ME);
    const conflict = statusAfter({ status: 'conflict', code: 'not_waiting', state, detail: 'not_waiting' });
    assert(packet?.kind === 'held' && packet.detail.includes('canceled'), `a ${state} packet holds the form`);
    assert(conflict.kind === 'held' && conflict.detail.includes('canceled'), `a ${state} refusal explains why`);
  }
  const gone = statusAfter(await new FakeReviewApi([{ ...mine, state: 'timed_out' }]).submitDecision('run-7', 'review', request), ME);
  assert(gone.kind === 'held' && gone.detail.includes('deadline passed'), 'a decision for a review that timed out (409 not_waiting) says so');
  const timed = new FakeReviewApi([mine]);
  timed.timeOut('run-7', 'review');
  assert(heldByPacket((await timed.getReview('run-7', 'review'))!, id, null, ME)?.kind === 'held', 'a timed-out packet holds the form');
  const asked = new FakeReviewApi([mine]);
  asked.askAgain('run-7', 'review');
  const stale = statusAfter(await asked.submitDecision('run-7', 'review', request), ME);
  assert(stale.kind === 'held' && stale.title === 'This review was asked again', 'a decision for an attempt that no longer waits (409 stale) says so');
  const invalid = statusAfter(await new FakeReviewApi([mine]).submitDecision('run-7', 'review', { ...request, verdict: 'ship' }), ME);
  assert(invalid.kind === 'invalid', 'a verdict the review does not offer leaves the form open with the problem');

  // Signed out.
  const out = new FakeReviewApi([mine], asks);
  out.signedOut = true;
  const threw = await out.getReview('run-7', 'review').then(() => null, (e: unknown) => e);
  assert(threw instanceof Error && threw.name === 'SignedOutError', 'reading a review while signed out is a signed-out error');
  assert(statusAfter(await out.submitDecision('run-7', 'review', request)).kind === 'signed_out', 'a decision while signed out shows the signed-out state');

  // The built-in review view.
  const { document, initialValues, skipped } = reviewDefaultView(mine);
  assert(REVIEW_DEFAULT_VIEW === 'agentenv/review-default' && document.format === 'agentenv-view/v1', 'the built-in view is an ordinary view document');
  const tree = validateTree(document.ui, { inputs: new Set(), scope: new Set(['report.md']), verdicts: mine.verdicts });
  const json = JSON.stringify(tree);
  assert(json.includes('"compare":"previous"'), 'it shows the files compared with the earlier round');
  assert(json.includes('"name":"score"') && json.includes('"options":["1","2","3","4","5"]'), 'an enum is a choice');
  assert(json.includes('"name":"follow_up"') && json.includes('"kind":"boolean"'), 'a boolean is a yes-or-no field');
  assert(json.includes('"multiple":true'), 'an array of choices is a multiple choice');
  assert(json.includes('"name":"notes"') && json.includes('"kind":"multiline"'), 'a long string is a multiline field');
  assert(json.includes('"name":"comment"'), 'it has a comment');
  assert(['approve', 'revise', 'reject'].every(v => json.includes(`"submit":"${v}"`)), "it has the step's verdicts");
  assert(initialValues.follow_up === false && skipped.join() === 'not a name!', 'defaults are kept and a field it cannot draw is named');
  assert(coerceValue(mine.form_schema!.properties!.score, '4') === 4, 'a numeric choice records a number');
  const prompt = file('prompt.md', 'mem://prompt');
  assert(editablePaths({ files: [prompt], editable: [] }).join() === 'prompt.md', 'a prompt is offered when no paths are specified');
  assert(editablePaths({ files: [prompt, ...mine.files], editable: ['report.md'] }).join() === 'report.md',
    'specified edits take precedence over the prompt');
  assert(editablePaths(mine).length === 0, 'other files are not offered for editing by default');
  const difficulty = { type: 'integer', minimum: 1, maximum: 5 };
  const rating = fieldFor('difficulty', difficulty);
  assert(rating?.type === 'choice' && rating.options.join() === '1,2,3,4,5', 'a bounded integer offers every score');
  assert(coerceValue(difficulty, '4') === 4, 'numbered choices store integers');
  assert(viewPath(team) === 'review/view.json' && viewPath(mine) === null, 'a view named by its path among the files');
  assert(roundOf(mine) === 1 && roundOf({ earlier_rounds: [{} as never, {} as never] }) === 3, 'the round is one past the earlier rounds');

  // What a review page draws beside the form: each collected Universe that names a view, and the static HTML.
  const crm = (path: string, view: string | null, id = 'run-7-crm'): ReviewFile => ({
    ...file(path, `mem://2/${path}`),
    step_id: 'collect-crm',
    universe: { id, version: 3, view },
  });
  const files = [file('report.md', 'mem://2/report.md'), crm('crm/accounts.jsonl', 'accounts'), crm('crm/notes.md', 'accounts'),
    crm('plain.txt', null, 'run-7-plain'), { ...file('overview.html', 'mem://2/overview.html'), content_type: 'text/html' }];
  const universes = collectedUniverses(files);
  assert(universes.length === 1 && universes[0]!.key === 'run-7-crm@3' && universes[0]!.view === 'accounts' &&
    universes[0]!.files.map(f => f.path).join() === 'crm/accounts.jsonl,crm/notes.md' && universes[0]!.steps.join() === 'collect-crm',
    'each collected Universe that names a view is drawn once, over its own files, and one that names none is not');
  assert(staticHtml(files).map(f => f.path).join() === 'overview.html', 'the static HTML among the files');

  // Round to round.
  const decidedIn = (instance_id: string, verdict: string) => ({
    state: 'continue' as const, verdict, comment: `${verdict} it`, values: {}, decision_id: verdict, decided_by: 'reviewer-2',
    decided_at: '2026-01-01T09:00:00Z', via: 'page', attempt_epoch: 0, edits_universe: null, edits: [], instance_id,
  });
  const third: ReviewPacket = {
    ...mine,
    files: [{ ...file('report.md', 'mem://3/report.md', 'mem://2/report.md'),
      earlier_edit: { object_url: 'mem://2/edit/report.md', content_type: 'text/markdown', artifact: null, sha256: 'x' } }],
    earlier_rounds: [
      { instance_id: 'run-6', run_id: 'run-6', step_id: 'review', attempt_epoch: 0, awaiting_at: null, state: 'continue', decision: decidedIn('run-6', 'revise'), files: [] },
      { instance_id: 'run-5', run_id: 'run-5', step_id: 'review', attempt_epoch: 0, awaiting_at: null, state: 'continue', decision: decidedIn('run-5', 'reject'), files: [file('a', 'b')] },
    ],
    earlier_decisions: [decidedIn('run-7', 'approve'), decidedIn('run-6', 'revise'), decidedIn('run-5', 'reject')],
  };
  const lines = earlierRounds(third);
  assert(lines.map(l => `${l.round}:${l.instanceId}:${l.decision?.verdict}`).join() === '1:run-5:reject,2:run-6:revise' && roundOf(third) === 3,
    'earlier rounds are listed oldest first, numbered, each with its decision');
  assert(earlierAttempts(third).map(d => d.verdict).join() === 'approve', "earlier attempts are this run's own earlier decisions, not the rounds'");
  const versions = earlierVersions(third.files);
  assert(versions.previous[0]?.objectUrl === 'mem://2/report.md' && versions.edited[0]?.objectUrl === 'mem://2/edit/report.md',
    "each file's earlier version and the earlier reviewer's edit of it, by path");

  // Asks.
  const replied = await api.replyToAsk('ask-1', 'Europe');
  const twice = await api.replyToAsk('ask-1', 'Asia');
  assert(replied.status === 'replied' && replied.ask.reply?.parts?.[0]?.text === 'Europe' && replied.ask.answered_by === 'local', 'the first reply answers the ask');
  assert(twice.status === 'conflict' && twice.code === 'already_answered' && twice.answered_by === 'local', 'a second reply is refused, naming who answered');
  assert((await api.listAsks()).length === 0, 'an answered ask leaves the list');

  if (failures > 0) {
    console.error(`\n${failures} review-pages assertion(s) failed`);
    process.exit(1);
  }
  console.log('\nAll review-pages smoke tests passed.');
}

void main();
