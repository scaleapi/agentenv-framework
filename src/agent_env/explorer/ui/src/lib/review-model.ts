/** What the review pages show, worked out apart from React so it can be tested: when a review started waiting and
 *  when it's due, who is asked, what a decision route's answer means for the form and for the run, and whether
 *  someone else decided while the page was open. */
import type {
  ContinueResult,
  DecisionResult,
  Me,
  RecordedDecision,
  ReviewFile,
  ReviewPacket,
  ReviewSummary,
} from './review-api';
import type { UniverseFile } from './universe-files';

export function ago(iso: string | null, now: number = Date.now()): string {
  if (!iso) return 'unknown';
  const ms = now - Date.parse(iso);
  if (!Number.isFinite(ms)) return iso;
  return `${span(Math.max(0, ms))} ago`;
}

export function due(iso: string | null, now: number = Date.now()): { text: string; overdue: boolean } {
  if (!iso) return { text: 'no deadline', overdue: false };
  const ms = Date.parse(iso) - now;
  if (!Number.isFinite(ms)) return { text: iso, overdue: false };
  return ms >= 0 ? { text: `in ${span(ms)}`, overdue: false } : { text: `overdue by ${span(-ms)}`, overdue: true };
}

function span(ms: number): string {
  const min = Math.round(ms / 60_000);
  if (min < 1) return 'less than a minute';
  if (min < 60) return `${min} min`;
  const h = Math.floor(min / 60);
  if (h < 48) return `${h} h ${min % 60 ? `${min % 60} min` : ''}`.trim();
  return `${Math.floor(h / 24)} days`;
}

export const when = (iso: string | null | undefined): string => (iso ? new Date(iso).toLocaleString() : 'an unknown time');

export function askedWho(r: Pick<ReviewSummary, 'assigned_reviewers' | 'assigned_groups'>): string {
  const parts = [...r.assigned_reviewers, ...r.assigned_groups.map(g => `group ${g}`)];
  return parts.length ? parts.join(', ') : 'anyone who may run the task';
}

export function sandboxesHeld(r: Pick<ReviewPacket, 'sandboxes'>): string {
  const n = r.sandboxes?.length ?? 0;
  return n === 0 ? 'holds no sandboxes' : `holds ${n} sandbox${n === 1 ? '' : 'es'}`;
}

/** The groups the inbox's filter offers: the caller's own and every group a listed review asks. */
export function groupsOf(reviews: Pick<ReviewSummary, 'assigned_groups'>[], me: Pick<Me, 'groups'> | null = null): string[] {
  return [...new Set([...(me?.groups ?? []), ...reviews.flatMap(r => r.assigned_groups)])].sort();
}

/** The inbox's second tab: every waiting review the caller may decide, those that name nobody included. */
export function decidable<T extends Pick<ReviewSummary, 'may_decide'>>(reviews: T[]): T[] {
  return reviews.filter(r => r.may_decide);
}

/** Who did something, as the person reading sees it: "you" when it was them. */
export function who(id: string | null | undefined, me: Pick<Me, 'id'> | null): string {
  if (!id) return 'someone';
  return me && id === me.id ? `${id} (you)` : id;
}

export function roundOf(packet: Pick<ReviewPacket, 'earlier_rounds'>): number {
  return (packet.earlier_rounds?.length ?? 0) + 1;
}

export type ContinueLine = { state: string; title: string; detail: string; retry: boolean };

/** What became of the run after a decision, as a line the page shows. Only `pending` can be retried, by sending the
 *  same decision again. */
export function continueLine(continued: ContinueResult | null): ContinueLine | null {
  if (!continued) return null;
  switch (continued.state) {
    case 'started':
      return {
        state: 'started',
        title: 'The run continues',
        detail: continued.run_id ? `Run ${continued.run_id} was started again.` : 'The run was started again.',
        retry: false,
      };
    case 'pending':
      return {
        state: 'pending',
        title: 'The decision is recorded, but the run did not start again',
        detail: `${continued.error ?? 'Starting it failed.'} Retrying sends the same decision again, which records nothing new and tries the run again.`,
        retry: true,
      };
    case 'in_process':
      return {
        state: 'in_process',
        title: 'The run reads the decision in its own process',
        detail: 'This explorer runs reviews in the process of their run, which continues on its own once it reads the decision.',
        retry: false,
      };
    case 'not_started':
      return {
        state: 'not_started',
        title: 'No run was started',
        detail: 'The run is not waiting any more, or another runner runs it; the decision is recorded either way.',
        retry: false,
      };
    default:
      return { state: continued.state, title: `The run: ${continued.state}`, detail: continued.error ?? '', retry: false };
  }
}

export type FormStatus =
  | { kind: 'open' }
  | { kind: 'submitting' }
  | { kind: 'recorded'; decision: RecordedDecision; repeated: boolean; continued: ContinueResult | null }
  | { kind: 'held'; title: string; detail: string }
  | { kind: 'signed_out'; detail: string }
  | { kind: 'invalid'; problems: string[] }
  | { kind: 'failed'; detail: string };

/** What a decision route's answer leaves the form as. A refusal that a retry can't fix holds the form, keeping what
 *  the person entered; a failure or values that don't fit leave it open to send again with the same decision_id. */
export function statusAfter(result: DecisionResult, me: Pick<Me, 'id'> | null = null): FormStatus {
  switch (result.status) {
    case 'recorded':
    case 'repeated':
      return { kind: 'recorded', decision: result.decision, repeated: result.status === 'repeated', continued: result.continued };
    case 'forbidden':
      return { kind: 'held', title: 'You are not asked to decide this review', detail: result.detail };
    case 'signed_out':
      return { kind: 'signed_out', detail: result.detail };
    case 'not_found':
      return { kind: 'held', title: 'There is no such review for you', detail: result.detail };
    case 'conflict':
      if (result.code === 'already_decided')
        return {
          kind: 'held',
          title: `Decided by ${who(result.decided_by, me)}${result.decided_at ? ` at ${when(result.decided_at)}` : ''}`,
          detail: `${result.verdict ? `It was decided ${result.verdict}. ` : ''}Your form is kept as you left it, and nothing of it was recorded.`,
        };
      if (result.code === 'stale')
        return {
          kind: 'held',
          title: 'This review was asked again',
          detail: `The step ran again${result.attempt_epoch != null ? ` (attempt ${result.attempt_epoch})` : ''}, so this decision is for an attempt that no longer waits. Reload to see the review it asks now.`,
        };
      return {
        kind: 'held',
        title: 'This review is no longer waiting',
        detail: result.state === 'timed_out'
          ? 'Its deadline passed before a decision.'
          : result.state === 'canceled' || result.state === 'cancelled'
            ? 'Its run was canceled before a decision.'
            : 'The run was ended or the review timed out before a decision.',
      };
    case 'invalid':
      return { kind: 'invalid', problems: result.problems };
    case 'error':
      return { kind: 'failed', detail: result.detail };
  }
}

/** What tells one recorded decision from another, a decision sent without a `decision_id` included. */
export const decisionKey = (d: Pick<RecordedDecision, 'decision_id' | 'decided_at' | 'decided_by'> | null | undefined): string | null =>
  d ? `${d.decision_id ?? ''}|${d.decided_by ?? ''}|${d.decided_at ?? ''}` : null;

/** Why the form is held because of the packet, or null: decided by someone else, before the page opened (the decision
 *  whose `decisionKey` is `seenAtOpen`) or while it was open; no longer waiting; or not the caller's to decide. A
 *  decision this page sent is not someone else's. */
export function heldByPacket(
  packet: ReviewPacket,
  ownDecisionId: string,
  seenAtOpen: string | null = null,
  me: Pick<Me, 'id'> | null = null,
): FormStatus | null {
  const d = packet.decision;
  if (d && d.decision_id !== ownDecisionId) {
    const by = who(d.decided_by, me);
    const line = `${by} recorded ${d.verdict ?? d.state} at ${when(d.decided_at)} via ${d.via ?? 'an unknown route'}`;
    if (seenAtOpen !== null && decisionKey(d) === seenAtOpen)
      return { kind: 'held', title: `Decided by ${by}`, detail: `${line}, before you opened this page.` };
    return {
      kind: 'held',
      title: `Decided by ${by} while you were reading`,
      detail: `${line}. Your form is kept as you left it, and sending it would record nothing.`,
    };
  }
  if (!d && packet.state !== 'awaiting') {
    const detail =
      packet.state === 'timed_out'
        ? `Its deadline${packet.deadline ? `, ${when(packet.deadline)},` : ''} passed before anyone decided.`
        : packet.state === 'canceled' || packet.state === 'cancelled'
          ? 'Its run was canceled before anyone decided.'
          : `Its state is ${packet.state}.`;
    return { kind: 'held', title: packet.state === 'timed_out' ? 'This review timed out' : 'This review is no longer waiting', detail };
  }
  if (!d && !packet.may_decide)
    return {
      kind: 'held',
      title: 'You are not asked to decide this review',
      detail: `It asks ${askedWho(packet)}${me ? `, and you are ${me.id}` : ''}. You can read it, but a decision you send would be refused.`,
    };
  return null;
}

export function newDecisionId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  if (c?.randomUUID) return c.randomUUID();
  const bytes = new Uint8Array(16);
  c?.getRandomValues?.(bytes);
  return [...bytes].map(b => b.toString(16).padStart(2, '0')).join('');
}

/** A packet's view reference as a path among its files, when it is one. */
export function viewPath(packet: Pick<ReviewPacket, 'view' | 'files'>): string | null {
  if (!packet.view) return null;
  const path = packet.view.replace(/^\.\//, '');
  return packet.files.some(f => f.path === path) ? path : null;
}

export function editablePaths(packet: Pick<ReviewPacket, 'editable' | 'files'>): string[] {
  if (packet.editable?.length) return [...new Set(packet.editable)];
  return packet.files.some(f => f.path === 'prompt.md') ? ['prompt.md'] : [];
}

/** The paths a decision edited. */
export const editedPaths = (decision: Pick<RecordedDecision, 'edits'>): string[] => (decision.edits ?? []).map(e => e.path);

export type CollectedUniverse = {
  /** `id@version`, which tells one collected Universe from another. */
  key: string;
  id: string;
  version: number;
  /** The view the Universe names. */
  view: string;
  /** The collect steps that stored it. */
  steps: string[];
  files: UniverseFile[];
};

/** The collected Universes among a packet's files that name a view, each with its own files, in the order the packet
 *  lists them: what a review page draws in object mode, each with the view its data names. */
export function collectedUniverses(files: ReviewFile[]): CollectedUniverse[] {
  const out = new Map<string, CollectedUniverse>();
  for (const f of files) {
    const u = f.universe;
    if (!u || !u.view) continue;
    const key = `${u.id}@${u.version}`;
    const entry = out.get(key) ?? { key, id: u.id, version: u.version, view: u.view, steps: [], files: [] };
    if (!entry.steps.includes(f.step_id)) entry.steps.push(f.step_id);
    entry.files.push({ path: f.path, objectUrl: f.object_url, contentType: f.content_type });
    out.set(key, entry);
  }
  return [...out.values()];
}

/** The static HTML files among a packet's files, which a review page draws as they are, each in a frame that may run
 *  and load nothing. */
export function staticHtml(files: ReviewFile[]): ReviewFile[] {
  return files.filter(f => !!f.object_url && (/^text\/html\b/i.test(f.content_type ?? '') || /\.html?$/i.test(f.path)));
}

export type RoundLine = { round: number; instanceId: string; runId: string | null; state: string; decision: RecordedDecision | null; files: number };

/** The rounds before this one, oldest first, each numbered, with its decision: what a review page lists under
 *  "Earlier rounds". */
export function earlierRounds(packet: Pick<ReviewPacket, 'earlier_rounds'>): RoundLine[] {
  const rounds = [...(packet.earlier_rounds ?? [])].reverse();
  return rounds.map((r, i) => ({
    round: i + 1,
    instanceId: r.instance_id,
    runId: r.run_id,
    state: r.state,
    decision: r.decision,
    files: r.files?.length ?? 0,
  }));
}

/** The decisions of earlier attempts of this round's review, as a step a rollback ran again asks again: the packet's
 *  earlier decisions made in this run's instance. */
export function earlierAttempts(packet: Pick<ReviewPacket, 'earlier_decisions' | 'instance_id'>): RecordedDecision[] {
  return (packet.earlier_decisions ?? []).filter(d => !d.instance_id || d.instance_id === packet.instance_id);
}

/** The earlier round's versions of a packet's files, and that round's reviewer's edits of them, by path. */
export function earlierVersions(files: ReviewFile[]): { previous: UniverseFile[]; edited: UniverseFile[] } {
  return {
    previous: files
      .filter(f => f.earlier?.object_url)
      .map(f => ({ path: f.path, objectUrl: f.earlier!.object_url, contentType: f.earlier!.content_type ?? f.content_type })),
    edited: files
      .filter(f => f.earlier_edit?.object_url)
      .map(f => ({ path: f.path, objectUrl: f.earlier_edit!.object_url, contentType: f.earlier_edit!.content_type ?? f.content_type })),
  };
}
