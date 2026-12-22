/**
 * Smoke test for the review client: the requests it sends to the review, ask and identity routes, that every one goes
 * with the browser's cookies and nothing else names the caller, and how it reads each answer.
 *
 * Runner: npm run test:smoke
 */
import { createHttpReviewApi, decisionResult, isSignedOut, replyResult, reviewHref } from './review-api';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

type Sent = { url: string; init?: RequestInit };
const sent: Sent[] = [];
let answer: { status: number; body: unknown } = { status: 200, body: { items: [] } };
const fetcher = async (url: string, init?: RequestInit) => {
  sent.push({ url, init });
  return new Response(JSON.stringify(answer.body), { status: answer.status, headers: { 'Content-Type': 'application/json' } });
};
const api = createHttpReviewApi(fetcher, '');

async function rejects(p: Promise<unknown>): Promise<unknown> {
  try {
    await p;
    return null;
  } catch (e) {
    return e;
  }
}

async function main() {
  answer = { status: 200, body: { items: [{ instance_id: 'i', step_id: 's' }], total: 7, limit: 1, offset: 0, has_more: true } };
  const listed = await api.listReviews({ assigned_to_me: true, group: 'legal' });
  assert(listed.items.length === 1 && listed.total === 7 && listed.has_more, 'the inbox reads items, the total and whether there are more');
  assert(sent.at(-1)?.url === '/api/v1/reviews?state=awaiting&assigned_to_me=true&group=legal', `the inbox asks for waiting reviews with its filters (${sent.at(-1)?.url})`);
  await api.listReviews({ group: ['legal', 'ops'], limit: 500, state: 'all' });
  assert(sent.at(-1)?.url === '/api/v1/reviews?group=legal&group=ops&limit=500', `groups repeat, every state sends none (${sent.at(-1)?.url})`);
  assert(sent.every(s => s.init?.credentials === 'same-origin'), 'every call goes with the browser cookies');

  answer = { status: 200, body: { id: 'ann', tenant: 'acme', groups: ['ops'], kind: 'person' } };
  const me = await api.getMe();
  assert(me.id === 'ann' && me.groups.join() === 'ops' && sent.at(-1)?.url === '/api/v1/me', 'who the caller is comes from /me');

  answer = { status: 401, body: { detail: 'no identity: this request names no caller the explorer accepts' } };
  assert(isSignedOut(await rejects(api.getMe())), 'a 401 from /me is a signed-out error');
  assert(isSignedOut(await rejects(api.listReviews({}))), 'a 401 from the list is a signed-out error');
  assert(isSignedOut(await rejects(api.getReview('i', 's'))), 'a 401 from the packet is a signed-out error');
  assert(isSignedOut(await rejects(api.listAsks())), 'a 401 from the asks is a signed-out error');

  answer = { status: 404, body: { detail: 'no such review' } };
  assert((await api.getReview('run/1', 'step a')) === null, 'a packet that is not there is null');
  assert(sent.at(-1)?.url === '/api/v1/reviews/run%2F1/step%20a', 'ids travel as one encoded segment each');

  const draftUrl = '/api/v1/reviews/run%2F1/step%20a/draft';
  answer = { status: 200, body: { draft: null } };
  assert(await api.getDraft?.('run/1', 'step a') === null && sent.at(-1)?.url === draftUrl,
    'a review with no saved draft starts empty');
  const draft = { values: { picks: ['a'] }, comment: 'Reviewing', edits: { 'note.txt': 'edited' }, attempt_epoch: 3 };
  answer = { status: 200, body: { draft: { ...draft, reviewer_id: 'ann', instance_id: 'run/1', step_id: 'step a', updated_at: '2026-01-01' } } };
  const saved = await api.saveDraft?.('run/1', 'step a', draft);
  const put = sent.at(-1)!;
  assert(put.url === draftUrl && put.init?.method === 'PUT' && put.init.credentials === 'same-origin' &&
    put.init.body === JSON.stringify(draft) && saved?.reviewer_id === 'ann', 'a draft sends the attempt and fields without a reviewer id');
  assert((await api.getDraft?.('run/1', 'step a'))?.edits['note.txt'] === 'edited', 'the current draft restores file edits');

  answer = {
    status: 200,
    body: {
      outcome: 'recorded',
      review: { instance_id: 'i', step_id: 's', state: 'continue' },
      decision: { decision_id: 'd1', verdict: 'approve', decided_by: 'ann' },
      continue: { run_id: 'run-1', state: 'started', error: null },
    },
  };
  const result = await api.submitDecision('i', 's', {
    decision_id: 'd1',
    verdict: 'approve',
    comment: 'ok',
    values: { risk: 'high' },
    edits: { 'report.md': { text: '# new' } },
    via: 'page',
    attempt_epoch: 2,
    decision_view: { ref: 'report-review', id: 'report-review', version: 2, source: 'stored' },
  });
  const request = sent.at(-1)!;
  const posted = JSON.parse(String(request.init?.body)) as Record<string, unknown>;
  assert(request.url === '/api/v1/reviews/i/s/decision' && request.init?.method === 'POST', 'a decision is posted to the review');
  assert(
    JSON.stringify(Object.keys(posted).sort()) ===
      '["attempt_epoch","comment","decision_id","decision_view","edits","values","verdict","via"]',
    'it carries the decision id, verdict, comment, values, edits, route, attempt and view, and never who decided',
  );
  assert(JSON.stringify(posted.edits) === '{"report.md":{"text":"# new"}}' && posted.via === 'page' && posted.attempt_epoch === 2,
    'edits go as {path: {text}}, with via page and the attempt the page showed');
  assert(result.status === 'recorded' && result.continued?.state === 'started' && result.review?.state === 'continue',
    'a recorded decision, with the review and the run it continued');

  const cases: [number, unknown, string][] = [
    [200, { outcome: 'repeated', decision: { decision_id: 'd1' }, continue: { run_id: 'r', state: 'pending', error: 'down' } }, 'repeated'],
    [401, { detail: 'no identity' }, 'signed_out'],
    [403, { detail: 'local may not decide review s' }, 'forbidden'],
    [404, { detail: 'no such review' }, 'not_found'],
    [409, { detail: { error: 'already_decided', decided_by: 'reviewer-2', decided_at: '2026-01-01T00:00:00Z', verdict: 'reject' } }, 'conflict'],
    [422, { detail: { error: 'invalid_decision', errors: ["values['risk']: 'extreme' is not one of ['low', 'high']"] } }, 'invalid'],
    [422, { detail: [{ loc: ['body', 'verdict'], msg: 'field required' }] }, 'invalid'],
    [500, { detail: 'boom' }, 'error'],
  ];
  for (const [status, body, expected] of cases) {
    assert(decisionResult(status, body).status === expected, `HTTP ${status} reads as ${expected}`);
  }
  const repeated = decisionResult(200, cases[0]![1]);
  assert(repeated.status === 'repeated' && repeated.continued?.state === 'pending' && repeated.continued.error === 'down',
    'a repeat says what became of the run this time');
  const conflict = decisionResult(409, cases[4]![1]);
  assert(conflict.status === 'conflict' && conflict.code === 'already_decided' && conflict.decided_by === 'reviewer-2' && conflict.verdict === 'reject',
    'an already-decided review names who decided, when and what');
  const stale = decisionResult(409, { detail: { error: 'stale', attempt_epoch: 3 } });
  assert(stale.status === 'conflict' && stale.code === 'stale' && stale.attempt_epoch === 3, 'a stale decision names the attempt that waits');
  const waiting = decisionResult(409, { detail: { error: 'not_waiting', state: 'timed_out' } });
  assert(waiting.status === 'conflict' && waiting.code === 'not_waiting' && waiting.state === 'timed_out', 'a review no longer waiting says its state');
  const invalid = decisionResult(422, cases[5]![1]);
  assert(invalid.status === 'invalid' && invalid.problems[0]!.includes("'extreme'"), "the review's own problems are listed");
  const fastapi = decisionResult(422, cases[6]![1]);
  assert(fastapi.status === 'invalid' && fastapi.problems[0] === 'body.verdict: field required', 'validation problems name their field');

  answer = { status: 200, body: { items: [{ ask_id: 'ask-1', text: 'Which region?', parts: [], state: 'working' }], total: 1 } };
  const asks = await api.listAsks();
  assert(asks.length === 1 && asks[0]!.ask_id === 'ask-1', 'the asks are read');

  answer = { status: 200, body: { ask_id: 'ask-1', state: 'completed', answered_by: 'ann' } };
  const replied = await api.replyToAsk('ask-1', 'Europe');
  assert(replied.status === 'replied' && replied.ask.answered_by === 'ann', 'a reply answers with the ask');
  assert(JSON.parse(String(sent.at(-1)?.init?.body)).text === 'Europe' && sent.at(-1)?.url === '/api/v1/asks/ask-1/reply', 'a reply sends its text');
  answer = { status: 409, body: { detail: { error: 'already_answered', answered_by: 'reviewer-2', answered_at: '2026-01-01T00:00:00Z' } } };
  const late = await api.replyToAsk('ask-1', 'Europe');
  assert(late.status === 'conflict' && late.code === 'already_answered' && late.answered_by === 'reviewer-2', 'a late reply to an ask names who answered');
  const gone = replyResult(409, { detail: { error: 'not_waiting', state: 'canceled' } });
  assert(gone.status === 'conflict' && gone.code === 'not_waiting' && gone.state === 'canceled', 'a reply to an ask its run stopped waiting for');
  assert(replyResult(401, { detail: 'no identity' }).status === 'signed_out', 'a reply while signed out');
  assert(sent.every(s => s.init?.credentials === 'same-origin') && sent.every(s => !s.url.includes('token')), 'still every call with cookies, and no token in any URL');

  assert(reviewHref({ instance_id: 'i', step_id: 's', review_url: '/reviews/i/s' }) === '/reviews/i/s', 'the review_url the API hands out is used');
  assert(reviewHref({ instance_id: 'i', step_id: 's', review_url: 'https://elsewhere.example/r' }) === '/reviews/i/s', 'an address elsewhere is not followed');
  assert(reviewHref({ instance_id: 'i', step_id: 's', review_url: '//elsewhere.example/r' }) === '/reviews/i/s', 'nor a protocol-relative one');

  if (failures > 0) {
    console.error(`\n${failures} review-api assertion(s) failed`);
    process.exit(1);
  }
  console.log('\nAll review-api smoke tests passed.');
}

void main();
