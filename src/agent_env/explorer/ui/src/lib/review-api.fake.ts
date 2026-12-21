/**
 * An in-memory ReviewApi for the review pages' smoke tests, keeping the rules the routes keep: who may decide
 * (`may_decide`), what `assigned_to_me` lists (only reviews that name the caller or one of the caller's groups), a
 * repeated decision_id answered with the decision already recorded, a second decision refused naming who decided, a
 * decision for another attempt refused as stale, the run's continue, and the first reply to an ask winning. Not
 * imported by any page.
 */
import type {
  Ask,
  ContinueResult,
  DecisionRequest,
  DecisionResult,
  Me,
  RecordedDecision,
  ReplyResult,
  ReviewApi,
  ReviewFilters,
  ReviewList,
  ReviewPacket,
  ReviewSummary,
} from './review-api';
import { SignedOutError } from './review-api';

const SUMMARY_KEYS = [
  'instance_id', 'step_id', 'label', 'state', 'assigned_reviewers', 'assigned_groups', 'awaiting_at', 'deadline',
  'attempt_epoch', 'run_id', 'task_id', 'task_version', 'verdict', 'decided_by', 'decided_at', 'may_decide',
  'review_url',
] as const;

export class FakeReviewApi implements ReviewApi {
  readonly calls: { method: string; args: unknown[] }[] = [];
  private reviews: Map<string, ReviewPacket>;
  private asks: Map<string, Ask>;
  /** What the next decision's continue answers; `pending` once makes the next one fail as a queue that is down. */
  continueState: ContinueResult['state'] = 'started';
  /** No one signed in: every call answers as a 401 does. */
  signedOut = false;

  constructor(
    reviews: ReviewPacket[],
    asks: Ask[] = [],
    private readonly identity: Me = { id: 'local', tenant: 'local', groups: ['reviewers'], kind: 'person' },
  ) {
    this.reviews = new Map(reviews.map(r => [`${r.instance_id}/${r.step_id}`, structuredClone(r)]));
    this.asks = new Map(asks.map(a => [a.ask_id, structuredClone(a)]));
  }

  private mayDecide(r: Pick<ReviewPacket, 'assigned_reviewers' | 'assigned_groups'>): boolean {
    if (!r.assigned_reviewers.length && !r.assigned_groups.length) return true;
    return this.asked(r);
  }

  private asked(r: Pick<ReviewPacket, 'assigned_reviewers' | 'assigned_groups'>): boolean {
    return r.assigned_reviewers.includes(this.identity.id) || r.assigned_groups.some(g => this.identity.groups.includes(g));
  }

  private gate(): void {
    if (this.signedOut) throw new SignedOutError();
  }

  private summary(r: ReviewPacket): ReviewSummary {
    const out = Object.fromEntries(SUMMARY_KEYS.map(k => [k, r[k]])) as ReviewSummary;
    return { ...out, may_decide: this.mayDecide(r) };
  }

  async getMe(): Promise<Me> {
    this.calls.push({ method: 'getMe', args: [] });
    this.gate();
    return structuredClone(this.identity);
  }

  async listReviews(filters: ReviewFilters): Promise<ReviewList> {
    this.calls.push({ method: 'listReviews', args: [filters] });
    this.gate();
    const groups = Array.isArray(filters.group) ? filters.group : filters.group ? [filters.group] : [];
    const state = filters.state ?? 'awaiting';
    const items = [...this.reviews.values()]
      .filter(
        r =>
          (state === 'all' || (state === 'done' ? r.state !== 'awaiting' : r.state === state)) &&
          (!filters.assigned_to_me || this.asked(r)) &&
          (!groups.length || r.assigned_groups.some(g => groups.includes(g))) &&
          (!filters.instance_id || r.instance_id === filters.instance_id),
      )
      .map(r => this.summary(r));
    return { items, total: items.length, limit: filters.limit ?? 50, offset: 0, has_more: false };
  }

  async getReview(instanceId: string, stepId: string): Promise<ReviewPacket | null> {
    this.calls.push({ method: 'getReview', args: [instanceId, stepId] });
    this.gate();
    const r = this.reviews.get(`${instanceId}/${stepId}`);
    return r ? { ...structuredClone(r), may_decide: this.mayDecide(r) } : null;
  }

  async submitDecision(instanceId: string, stepId: string, request: DecisionRequest): Promise<DecisionResult> {
    this.calls.push({ method: 'submitDecision', args: [instanceId, stepId, request] });
    if (this.signedOut) return { status: 'signed_out', detail: 'no identity' };
    const r = this.reviews.get(`${instanceId}/${stepId}`);
    if (!r) return { status: 'not_found', detail: 'no such review' };
    if (!this.mayDecide(r)) return { status: 'forbidden', detail: `${this.identity.id} may not decide review ${stepId}` };
    if (request.attempt_epoch != null && r.attempt_epoch != null && request.attempt_epoch !== r.attempt_epoch)
      return { status: 'conflict', code: 'stale', attempt_epoch: r.attempt_epoch, detail: 'stale' };
    if (r.decision) {
      if (r.decision.decision_id === request.decision_id && r.decision.decided_by === this.identity.id)
        return { status: 'repeated', decision: r.decision, review: this.summary(r), continued: this.continued(r) };
      return {
        status: 'conflict',
        code: 'already_decided',
        decided_by: r.decision.decided_by,
        decided_at: r.decision.decided_at,
        verdict: r.decision.verdict,
        detail: 'already_decided',
      };
    }
    if (r.state !== 'awaiting') return { status: 'conflict', code: 'not_waiting', state: r.state, detail: 'not_waiting' };
    if (!r.verdicts.includes(request.verdict))
      return { status: 'invalid', problems: [`verdict ${JSON.stringify(request.verdict)} is not one of the review's verdicts`] };
    const state = request.verdict === 'reject' ? 'abort' : 'continue';
    const decision: RecordedDecision = {
      state,
      verdict: request.verdict,
      comment: request.comment,
      values: request.values,
      decision_id: request.decision_id,
      decided_by: this.identity.id,
      decided_at: new Date().toISOString(),
      via: request.via,
      attempt_epoch: r.attempt_epoch,
      edits_universe: Object.keys(request.edits).length ? { id: `${instanceId}-edits`, version: 1 } : null,
      edits: Object.keys(request.edits).map(path => ({
        path,
        sha256: 'x',
        object_url: `mem://edits/${path}`,
        content_type: 'text/plain',
        artifact: { id: `${instanceId}-edits/${path}`, version: 1 },
      })),
      decision_view: request.decision_view ?? null,
    };
    Object.assign(r, { decision, state, verdict: decision.verdict, decided_by: decision.decided_by, decided_at: decision.decided_at });
    return { status: 'recorded', decision, review: this.summary(r), continued: this.continued(r) };
  }

  private continued(r: ReviewPacket): ContinueResult {
    const state = this.continueState;
    if (state === 'pending') this.continueState = 'started';
    return { run_id: r.run_id, state, error: state === 'pending' ? 'ConnectionError: the queue is down' : null };
  }

  /** Someone else decides while a page is open. */
  decideElsewhere(instanceId: string, stepId: string, decidedBy: string, verdict = 'approve'): void {
    const r = this.reviews.get(`${instanceId}/${stepId}`)!;
    r.decision = {
      state: 'continue',
      verdict,
      comment: '',
      values: {},
      decision_id: 'elsewhere',
      decided_by: decidedBy,
      decided_at: '2026-01-01T00:00:00Z',
      via: 'mcp',
      attempt_epoch: r.attempt_epoch,
      edits_universe: null,
      edits: [],
    };
    r.state = 'continue';
  }

  cancel(instanceId: string, stepId: string): void {
    this.reviews.get(`${instanceId}/${stepId}`)!.state = 'canceled';
  }

  timeOut(instanceId: string, stepId: string): void {
    this.reviews.get(`${instanceId}/${stepId}`)!.state = 'timed_out';
  }

  /** A rollback ran the step again: the review asks for a later attempt. */
  askAgain(instanceId: string, stepId: string): void {
    const r = this.reviews.get(`${instanceId}/${stepId}`)!;
    r.attempt_epoch = (r.attempt_epoch ?? 0) + 1;
  }

  async listAsks(): Promise<Ask[]> {
    this.calls.push({ method: 'listAsks', args: [] });
    this.gate();
    return [...this.asks.values()].filter(a => a.state === 'working');
  }

  async replyToAsk(askId: string, text: string): Promise<ReplyResult> {
    this.calls.push({ method: 'replyToAsk', args: [askId, text] });
    if (this.signedOut) return { status: 'signed_out', detail: 'no identity' };
    const ask = this.asks.get(askId);
    if (!ask) return { status: 'not_found', detail: 'no such ask' };
    if (ask.state === 'canceled') return { status: 'conflict', code: 'not_waiting', state: ask.state, detail: 'not_waiting' };
    if (ask.state !== 'working')
      return { status: 'conflict', code: 'already_answered', answered_by: ask.answered_by, answered_at: ask.answered_at, detail: 'already_answered' };
    Object.assign(ask, {
      state: 'completed',
      reply: { role: 'user', parts: [{ kind: 'text', text }] },
      answered_by: this.identity.id,
      answered_at: new Date().toISOString(),
    });
    return { status: 'replied', ask: structuredClone(ask) };
  }
}
