/**
 * The review, human-ask and identity routes the review pages call, behind one interface so a page can be tested
 * against a fake.
 *
 * Routes: `GET /api/v1/me` (who the caller is), `GET /api/v1/reviews` (filters `state`, `assigned_to_me`, `group`,
 * `instance_id`, paged by `limit` and `offset`), `GET /api/v1/reviews/{instance_id}/{step_id}` (the packet), `POST
 * /api/v1/reviews/{instance_id}/{step_id}/decision`, `GET` and `PUT` on the review's `/draft`, `GET /api/v1/asks`
 * and `POST /api/v1/asks/{ask_id}/reply`.
 *
 * The caller's identity is the server's to resolve: a page never sends who it is, and every call is same-origin with
 * the browser's cookies, which is how a hosted explorer knows its signed-in person. No token goes in a URL or in
 * storage. A 401 from any route is a `SignedOutError` (or a `signed_out` answer) the page shows as such.
 *
 * A decision carries a `decision_id` the page makes once per form, so sending it again is answered with the decision
 * already recorded, and that answer tries the run's continue again.
 */
import { BACKEND_URL, apiFetch } from '../components/shared';

export type ReviewState = 'awaiting' | 'continue' | 'abort' | 'canceled' | 'cancelled' | 'timed_out';

/** The caller as the explorer's identity resolver names it. */
export type Me = { id: string; tenant: string; groups: string[]; kind: 'person' | 'service' | string };

/** A review as the list gives it. `may_decide` is whether the caller may decide it. */
export type ReviewSummary = {
  instance_id: string;
  step_id: string;
  label: string | null;
  state: ReviewState;
  assigned_reviewers: string[];
  assigned_groups: string[];
  awaiting_at: string | null;
  deadline: string | null;
  attempt_epoch: number | null;
  run_id: string | null;
  task_id: string | null;
  task_version: number | null;
  verdict: string | null;
  decided_by: string | null;
  decided_at: string | null;
  may_decide: boolean;
  review_url: string | null;
};

export type ReviewList = { items: ReviewSummary[]; total: number; limit: number; offset: number; has_more: boolean };

export type ArtifactRef = { id: string; version: number };

/** A stored file as the object route serves it. */
export type StoredObject = { object_url: string | null; content_type: string | null; artifact: ArtifactRef | null };

/** The collected Universe a file belongs to, and the view that Universe names, if any. */
export type UniverseRef = { id: string; version: number; view: string | null };

export type ReviewFile = StoredObject & {
  /** The collect step that stored it. */
  step_id: string;
  path: string;
  /** The earlier round's version of this file, when there was an earlier round with it. */
  earlier: StoredObject | null;
  /** That round's reviewer's edit of it, when they edited it. */
  earlier_edit: (StoredObject & { sha256: string | null }) | null;
  universe?: UniverseRef | null;
};

export type RecordedEdit = StoredObject & { path: string; sha256: string | null; size?: number | null };

/** The view a decision was made in, recorded with the decision. */
export type DecisionView = {
  ref: string;
  id?: string;
  version?: number;
  source: 'stored' | 'file' | 'built-in';
};

export type RecordedDecision = {
  state: ReviewState;
  verdict: string | null;
  comment: string | null;
  values: Record<string, unknown> | null;
  decision_id: string | null;
  decided_by: string | null;
  decided_by_tenant?: string | null;
  decided_by_kind?: string | null;
  decided_at: string | null;
  via: 'page' | 'mcp' | 'cli' | string | null;
  attempt_epoch: number | null;
  edits_universe: ArtifactRef | null;
  edits: RecordedEdit[];
  decision_view?: DecisionView | null;
  /** On an earlier decision: the run instance it was made in. */
  instance_id?: string;
};

export type ReviewRun = {
  run_id: string;
  runner: string;
  status: string;
  created_at_utc?: string | null;
  started_at_utc?: string | null;
  finished_at_utc?: string | null;
  error?: string | null;
  waiting?: Record<string, unknown> | null;
};

export type ReviewSandbox = { sandbox_id: string; sandbox_type: string; slot: string };

export type EarlierRound = {
  instance_id: string;
  run_id: string | null;
  step_id: string;
  attempt_epoch: number | null;
  awaiting_at: string | null;
  state: ReviewState;
  decision: RecordedDecision | null;
  files: ReviewFile[];
};

export type JsonSchema = {
  type?: string | string[];
  title?: string;
  description?: string;
  enum?: unknown[];
  default?: unknown;
  minLength?: number;
  maxLength?: number;
  minimum?: number;
  maximum?: number;
  format?: string;
  items?: JsonSchema;
  minItems?: number;
  maxItems?: number;
  properties?: Record<string, JsonSchema>;
  additionalProperties?: boolean | JsonSchema;
  minProperties?: number;
  maxProperties?: number;
  required?: string[];
};

export type ReviewPacket = ReviewSummary & {
  instructions: string | null;
  verdicts: string[];
  form_schema: JsonSchema | null;
  editable?: string[];
  /** A view id (`id` or `id:version`), a path among `files`, or null for the built-in review view. */
  view: string | null;
  timeout_seconds?: number | null;
  upstream?: Record<string, unknown>;
  /** The run the review holds, or null when there is no run record. */
  run: ReviewRun | null;
  /** The sandboxes the waiting run keeps up; empty once it holds none. */
  sandboxes: ReviewSandbox[];
  files: ReviewFile[];
  /** This review's decision, once one is recorded. */
  decision: RecordedDecision | null;
  /** Decisions of earlier attempts of this review, then of earlier rounds, newest first. */
  earlier_decisions: RecordedDecision[];
  /** The rounds before this one, newest first. */
  earlier_rounds: EarlierRound[];
};

export type ReviewDraft = {
  instance_id: string;
  step_id: string;
  reviewer_id: string;
  values: Record<string, unknown>;
  comment: string;
  edits: Record<string, string>;
  attempt_epoch: number | null;
  updated_at: string;
};

type DraftUpdate = Partial<Pick<ReviewDraft, 'values' | 'comment' | 'edits' | 'attempt_epoch'>>;

export type EditedContent = { text: string } | { base64: string };

export type DecisionRequest = {
  decision_id: string;
  verdict: string;
  comment: string;
  values: Record<string, unknown>;
  /** Each edited file's new content, by its path among the packet's files. */
  edits: Record<string, EditedContent>;
  via: 'page';
  /** The attempt the page showed; a decision for another attempt is refused as stale. */
  attempt_epoch: number | null;
  decision_view?: DecisionView;
};

export type ContinueState = 'started' | 'pending' | 'in_process' | 'not_started';
/** What became of the run after a decision: started again, pending (starting it failed; sending the decision again
 *  retries), continuing in its own process, or not started (it isn't waiting, or another runner runs it). */
export type ContinueResult = { run_id: string | null; state: ContinueState | string; error: string | null };

export type ConflictCode = 'already_decided' | 'not_waiting' | 'stale';

export type DecisionResult =
  | {
      status: 'recorded' | 'repeated';
      decision: RecordedDecision;
      review: ReviewSummary | null;
      continued: ContinueResult | null;
    }
  | { status: 'signed_out'; detail: string }
  | { status: 'forbidden'; detail: string }
  | { status: 'not_found'; detail: string }
  | {
      status: 'conflict';
      code: ConflictCode;
      decided_by?: string | null;
      decided_at?: string | null;
      verdict?: string | null;
      state?: string | null;
      attempt_epoch?: number | null;
      detail: string;
    }
  | { status: 'invalid'; problems: string[] }
  | { status: 'error'; detail: string };

export type AskState = 'working' | 'completed' | 'canceled' | string;
export type AskPart = { kind: string; text?: string; data?: unknown; [key: string]: unknown };
export type AskMessage = { role?: string; parts?: AskPart[]; [key: string]: unknown };

export type Ask = {
  ask_id: string;
  instance_id: string | null;
  run_id: string | null;
  task_id: string | null;
  context_id: string;
  text: string | null;
  parts: AskPart[];
  state: AskState;
  asked_at: string;
  asked_by?: string | null;
  reply?: AskMessage | null;
  answered_by?: string | null;
  answered_at?: string | null;
  canceled_at?: string | null;
};

export type ReplyResult =
  | { status: 'replied'; ask: Ask }
  | {
      status: 'conflict';
      code: 'already_answered' | 'not_waiting';
      answered_by?: string | null;
      answered_at?: string | null;
      state?: string | null;
      detail: string;
    }
  | { status: 'signed_out'; detail: string }
  | { status: 'not_found'; detail: string }
  | { status: 'error'; detail: string };

export type ReviewQuery = {
  /** Defaults to `awaiting`. Use `done` for terminal reviews or `all` for every state. */
  state?: ReviewState | 'done' | 'all';
  /** Only reviews that name the caller or one of the caller's groups. */
  assigned_to_me?: boolean;
  /** Only reviews that name this group, or any of these. */
  group?: string | string[];
  instance_id?: string;
  limit?: number;
  offset?: number;
};

export type ReviewFilters = ReviewQuery;

export interface ReviewApi {
  getMe(): Promise<Me>;
  listReviews(filters: ReviewFilters): Promise<ReviewList>;
  getReview(instanceId: string, stepId: string): Promise<ReviewPacket | null>;
  getDraft?(instanceId: string, stepId: string): Promise<ReviewDraft | null>;
  saveDraft?(instanceId: string, stepId: string, draft: DraftUpdate): Promise<ReviewDraft | null>;
  submitDecision(instanceId: string, stepId: string, request: DecisionRequest): Promise<DecisionResult>;
  listAsks(): Promise<Ask[]>;
  replyToAsk(askId: string, text: string): Promise<ReplyResult>;
}

/** A route answered 401: the explorer doesn't know who the browser is. */
export class SignedOutError extends Error {
  readonly signedOut = true;
  constructor(detail = 'no identity') {
    super(detail);
    this.name = 'SignedOutError';
  }
}

export const isSignedOut = (e: unknown): boolean =>
  e instanceof SignedOutError || (!!e && typeof e === 'object' && (e as { signedOut?: unknown }).signedOut === true);

export const reviewPath = (instanceId: string, stepId: string) =>
  `/reviews/${encodeURIComponent(instanceId)}/${encodeURIComponent(stepId)}`;

/** Where a review's page is: the `review_url` the API hands out when it is a path on this explorer, else its own. */
export function reviewHref(review: Pick<ReviewSummary, 'instance_id' | 'step_id' | 'review_url'>): string {
  const url = review.review_url;
  return url && url.startsWith('/') && !url.startsWith('//') ? url : reviewPath(review.instance_id, review.step_id);
}

/** An ask's question as text: its `text`, else its text parts. */
export function askText(ask: Pick<Ask, 'text' | 'parts'>): string {
  if (ask.text) return ask.text;
  return (ask.parts ?? [])
    .filter(p => p && p.kind === 'text' && typeof p.text === 'string')
    .map(p => p.text)
    .join('\n');
}

async function body(res: Response): Promise<unknown> {
  try {
    return await res.json();
  } catch {
    return null;
  }
}

function detailOf(payload: unknown): unknown {
  return payload && typeof payload === 'object' && 'detail' in payload ? (payload as { detail: unknown }).detail : payload;
}

const text = (v: unknown, fallback: string) =>
  typeof v === 'string'
    ? v
    : v && typeof v === 'object' && typeof (v as { message?: unknown }).message === 'string'
      ? (v as { message: string }).message
      : fallback;

const record = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const optStr = (v: unknown): string | null => (typeof v === 'string' ? v : null);

/** FastAPI's validation answer, or the decision route's `invalid_decision` `errors`, as lines a person can read. */
function problemsOf(detail: unknown): string[] {
  if (Array.isArray(detail))
    return detail.map(p =>
      p && typeof p === 'object' && 'msg' in p
        ? `${((p as { loc?: unknown[] }).loc ?? []).join('.')}: ${String((p as { msg: unknown }).msg)}`
        : String(p),
    );
  const d = record(detail);
  if (Array.isArray(d.errors)) return d.errors.map(String);
  return [text(detail, 'the decision does not fit the review')];
}

/** A decision route's answer as the page shows it. */
export function decisionResult(status: number, payload: unknown): DecisionResult {
  const detail = detailOf(payload);
  if (status === 200 || status === 201) {
    const p = record(payload);
    return {
      status: p.outcome === 'repeated' ? 'repeated' : 'recorded',
      decision: p.decision as RecordedDecision,
      review: (p.review as ReviewSummary | undefined) ?? null,
      continued: (p.continue as ContinueResult | undefined) ?? null,
    };
  }
  if (status === 401) return { status: 'signed_out', detail: text(detail, 'no identity') };
  if (status === 403) return { status: 'forbidden', detail: text(detail, 'not allowed') };
  if (status === 404) return { status: 'not_found', detail: text(detail, 'no such review') };
  if (status === 409) {
    const d = record(detail);
    const raw = typeof detail === 'string' ? detail : String(d.error ?? '');
    const code: ConflictCode = raw === 'stale' ? 'stale' : raw === 'not_waiting' ? 'not_waiting' : 'already_decided';
    return {
      status: 'conflict',
      code,
      decided_by: optStr(d.decided_by),
      decided_at: optStr(d.decided_at),
      verdict: optStr(d.verdict),
      state: optStr(d.state),
      attempt_epoch: typeof d.attempt_epoch === 'number' ? d.attempt_epoch : null,
      detail: code,
    };
  }
  if (status === 422) return { status: 'invalid', problems: problemsOf(detail) };
  return { status: 'error', detail: `HTTP ${status}: ${text(detail, 'the decision was not recorded')}` };
}

/** A reply route's answer as the inbox shows it. */
export function replyResult(status: number, payload: unknown): ReplyResult {
  const detail = detailOf(payload);
  if (status === 200) return { status: 'replied', ask: payload as Ask };
  if (status === 401) return { status: 'signed_out', detail: text(detail, 'no identity') };
  if (status === 404) return { status: 'not_found', detail: text(detail, 'no such ask') };
  if (status === 409) {
    const d = record(detail);
    const code = d.error === 'not_waiting' ? 'not_waiting' : 'already_answered';
    return {
      status: 'conflict',
      code,
      answered_by: optStr(d.answered_by),
      answered_at: optStr(d.answered_at),
      state: optStr(d.state),
      detail: code,
    };
  }
  return { status: 'error', detail: `HTTP ${status}: ${text(detail, 'the reply was not sent')}` };
}

export function createHttpReviewApi(
  fetcher: (input: string, init?: RequestInit) => Promise<Response> = apiFetch,
  base: string = BACKEND_URL,
): ReviewApi {
  const enc = encodeURIComponent;
  // Same-origin with the browser's cookies, whatever the fetcher's default.
  const call = (url: string, init: RequestInit = {}) => fetcher(`${base}${url}`, { ...init, credentials: 'same-origin' });
  const read = async (url: string, what: string, init?: RequestInit): Promise<unknown> => {
    const res = await call(url, init);
    if (res.status === 401) throw new SignedOutError(text(detailOf(await body(res)), 'no identity'));
    if (!res.ok) throw new Error(`${what}: HTTP ${res.status}`);
    return body(res);
  };
  const draft = async (instanceId: string, stepId: string, init?: RequestInit) => {
    const url = `/api/v1/reviews/${enc(instanceId)}/${enc(stepId)}/draft`;
    const result = await read(url, 'review draft', init) as { draft: ReviewDraft | null };
    return result.draft;
  };
  const post = async (url: string, payload: unknown) => {
    const res = await call(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return { status: res.status, payload: await body(res) };
  };
  return {
    async getMe() {
      return (await read('/api/v1/me', 'who you are')) as Me;
    },
    async listReviews(filters) {
      const q = new URLSearchParams();
      if (filters.state !== 'all') q.set('state', filters.state ?? 'awaiting');
      if (filters.assigned_to_me) q.set('assigned_to_me', 'true');
      for (const g of Array.isArray(filters.group) ? filters.group : filters.group ? [filters.group] : []) q.append('group', g);
      if (filters.instance_id) q.set('instance_id', filters.instance_id);
      if (filters.limit != null) q.set('limit', String(filters.limit));
      if (filters.offset != null) q.set('offset', String(filters.offset));
      const query = q.toString();
      const listed = record(await read(`/api/v1/reviews${query ? `?${query}` : ''}`, 'reviews'));
      const items = Array.isArray(listed.items) ? (listed.items as ReviewSummary[]) : [];
      return {
        items,
        total: typeof listed.total === 'number' ? listed.total : items.length,
        limit: typeof listed.limit === 'number' ? listed.limit : items.length,
        offset: typeof listed.offset === 'number' ? listed.offset : 0,
        has_more: listed.has_more === true,
      };
    },
    async getReview(instanceId, stepId) {
      const res = await call(`/api/v1/reviews/${enc(instanceId)}/${enc(stepId)}`);
      if (res.status === 404) return null;
      if (res.status === 401) throw new SignedOutError(text(detailOf(await body(res)), 'no identity'));
      if (!res.ok) throw new Error(`review: HTTP ${res.status}`);
      return (await body(res)) as ReviewPacket;
    },
    getDraft: draft,
    saveDraft(instanceId, stepId, update) {
      const body = JSON.stringify(update);
      return draft(instanceId, stepId, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body,
        keepalive: new TextEncoder().encode(body).length <= 64 * 1024,
      });
    },
    async submitDecision(instanceId, stepId, request) {
      try {
        const { status, payload } = await post(`/api/v1/reviews/${enc(instanceId)}/${enc(stepId)}/decision`, request);
        return decisionResult(status, payload);
      } catch (e) {
        return { status: 'error', detail: e instanceof Error ? e.message : String(e) };
      }
    },
    async listAsks() {
      const listed = record(await read('/api/v1/asks?limit=200', 'asks'));
      return Array.isArray(listed.items) ? (listed.items as Ask[]) : [];
    },
    async replyToAsk(askId, reply) {
      try {
        const { status, payload } = await post(`/api/v1/asks/${enc(askId)}/reply`, { text: reply });
        return replyResult(status, payload);
      } catch (e) {
        return { status: 'error', detail: e instanceof Error ? e.message : String(e) };
      }
    },
  };
}
