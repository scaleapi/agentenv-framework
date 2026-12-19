import { useCallback, useEffect, useState } from 'react';
import { Inbox, RefreshCw } from 'lucide-react';
import {
  askText,
  createHttpReviewApi,
  isSignedOut,
  reviewHref,
  type Ask,
  type Me,
  type ReviewApi,
  type ReviewSummary,
} from '../lib/review-api';
import { ago, askedWho, decidable, due, groupsOf, who } from '../lib/review-model';
import { IdentityBadge, SignedOut } from './review-identity';

const POLL_MS = 5000;
const LIMIT = 500;
const defaultApi = createHttpReviewApi();

type Tab = 'assigned' | 'decidable';
const TABS: [Tab, string][] = [
  ['assigned', 'Assigned to me'],
  ['decidable', 'All I can decide'],
];

/** The reviews waiting for a decision, in two tabs: those assigned to the caller (naming them or one of their groups)
 *  and every one the caller may decide, those that name nobody included; then the questions runs are asking people.
 *  Polled. */
export function ReviewInboxPage({
  api = defaultApi,
  onOpen,
}: {
  api?: ReviewApi;
  onOpen: (review: ReviewSummary) => void;
}) {
  const [tab, setTab] = useState<Tab>('assigned');
  const [group, setGroup] = useState('');
  const [me, setMe] = useState<Me | null>(null);
  const [reviews, setReviews] = useState<{ items: ReviewSummary[]; total: number; hasMore: boolean } | null>(null);
  const [groups, setGroups] = useState<string[]>([]);
  const [asks, setAsks] = useState<Ask[] | null>(null);
  const [answered, setAnswered] = useState<{ ask: string; reply: string }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [signedOut, setSignedOut] = useState(false);
  const [updated, setUpdated] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());

  const refresh = useCallback(async () => {
    try {
      const groupFilter = group || undefined;
      const [caller, listed, everyone, waiting] = await Promise.all([
        api.getMe(),
        api.listReviews(tab === 'assigned' ? { assigned_to_me: true, group: groupFilter, limit: LIMIT } : { group: groupFilter, limit: LIMIT }),
        api.listReviews({ limit: LIMIT }),
        api.listAsks(),
      ]);
      const items = tab === 'assigned' ? listed.items : decidable(listed.items);
      setMe(caller);
      setReviews({ items, total: tab === 'assigned' ? listed.total : items.length, hasMore: listed.has_more });
      setGroups(groupsOf(everyone.items, caller));
      setAsks(waiting);
      setError(null);
      setSignedOut(false);
      setUpdated(Date.now());
    } catch (e) {
      if (isSignedOut(e)) setSignedOut(true);
      else setError(e instanceof Error ? e.message : String(e));
    }
    setNow(Date.now());
  }, [api, tab, group]);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  return (
    <div className="p-8 flex flex-col gap-6 max-w-6xl" data-page="review-inbox">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <h1 className="text-2xl font-semibold flex items-center gap-2">
          <Inbox size={20} /> Reviews
        </h1>
        <div className="flex items-center gap-4">
          <IdentityBadge me={signedOut ? null : me} />
          <button
            type="button"
            onClick={() => void refresh()}
            className="inline-flex items-center gap-1.5 text-xs text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
          >
            <RefreshCw size={12} />
            {updated ? `refreshed ${ago(new Date(updated).toISOString(), now)}` : 'loading'}
          </button>
        </div>
      </div>

      {signedOut ? (
        <SignedOut what="reviews or questions" />
      ) : (
        <>
          <div className="flex items-end justify-between gap-4 flex-wrap border-b border-[var(--border)]">
            <div className="flex gap-1" role="tablist" aria-label="Which reviews">
              {TABS.map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={tab === key}
                  data-inbox-tab={key}
                  onClick={() => setTab(key)}
                  className={`px-3 py-1.5 text-sm -mb-px border-b-2 transition-colors ${
                    tab === key
                      ? 'border-[var(--foreground)] text-[var(--foreground)] font-medium'
                      : 'border-transparent text-[var(--muted-foreground)] hover:text-[var(--foreground)]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <label className="inline-flex items-center gap-2 text-sm pb-1.5">
              Group
              <select
                value={group}
                onChange={e => setGroup(e.target.value)}
                data-group-filter=""
                className="rounded border border-[var(--border)] bg-[var(--background)] px-2 py-1 text-sm"
              >
                <option value="">any</option>
                {groups.map(g => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {error && <p className="text-sm text-red-600">Could not read the reviews: {error}</p>}

          <section>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2" data-review-count={reviews?.items.length ?? ''}>
              Waiting for a decision{reviews ? ` (${reviews.items.length})` : ''}
              {reviews?.hasMore ? ` · showing the newest ${reviews.items.length} of ${reviews.total}` : ''}
            </h2>
            {reviews === null ? (
              <p className="text-sm text-[var(--muted-foreground)]">Loading…</p>
            ) : reviews.items.length === 0 ? (
              <p className="text-sm text-[var(--muted-foreground)]">
                {tab === 'assigned'
                  ? 'Nothing waiting names you or your groups. "All I can decide" also lists reviews that name nobody.'
                  : 'Nothing is waiting that you may decide.'}
              </p>
            ) : (
              <div className="rounded-lg border border-[var(--border)] overflow-auto">
                <table className="min-w-full text-sm" data-review-list={tab}>
                  <thead className="bg-[var(--secondary)] text-xs text-[var(--muted-foreground)]">
                    <tr>
                      {['Review', 'Task and run', 'Asked', 'Waiting since', 'Deadline'].map(h => (
                        <th key={h} className="px-3 py-2 text-left font-semibold whitespace-nowrap">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {reviews.items.map(r => {
                      const deadline = due(r.deadline, now);
                      return (
                        <tr
                          key={`${r.instance_id}/${r.step_id}`}
                          data-review={`${r.instance_id}/${r.step_id}`}
                          className="border-t border-[var(--border)] hover:bg-[var(--accent)] cursor-pointer"
                          onClick={() => onOpen(r)}
                        >
                          <td className="px-3 py-2">
                            <a
                              href={reviewHref(r)}
                              onClick={e => {
                                if (e.metaKey || e.ctrlKey || e.button !== 0) return;
                                e.preventDefault();
                              }}
                              className="font-medium hover:underline"
                            >
                              {r.label ?? r.step_id}
                            </a>
                            <div className="text-xs text-[var(--muted-foreground)] font-mono">{r.step_id}</div>
                          </td>
                          <td className="px-3 py-2 font-mono text-xs">
                            {r.task_id ?? '—'}
                            {r.task_version != null ? ` v${r.task_version}` : ''}
                            <div className="text-[var(--muted-foreground)]">{r.run_id ?? r.instance_id}</div>
                          </td>
                          <td className="px-3 py-2 text-xs">{askedWho(r)}</td>
                          <td className="px-3 py-2 text-xs whitespace-nowrap">{ago(r.awaiting_at, now)}</td>
                          <td className={`px-3 py-2 text-xs whitespace-nowrap ${deadline.overdue ? 'text-red-600 font-medium' : ''}`}>
                            {deadline.text}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
              Questions from runs{asks ? ` (${asks.length})` : ''}
            </h2>
            {answered.length > 0 && (
              <ul className="mb-3 flex flex-col gap-1 text-xs text-emerald-800" data-ask-answered="">
                {answered.map(a => (
                  <li key={a.ask}>
                    You answered “{a.ask}”: “{a.reply}”.
                  </li>
                ))}
              </ul>
            )}
            {asks === null ? null : asks.length === 0 ? (
              <p className="text-sm text-[var(--muted-foreground)]">No run is asking anything.</p>
            ) : (
              <div className="flex flex-col gap-3">
                {asks.map(ask => (
                  <AskCard
                    key={ask.ask_id}
                    ask={ask}
                    api={api}
                    me={me}
                    now={now}
                    onAnswered={reply => {
                      setAnswered(prev => [...prev.slice(-4), { ask: askText(ask), reply }]);
                      void refresh();
                    }}
                    onSignedOut={() => setSignedOut(true)}
                  />
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

function AskCard({
  ask,
  api,
  me,
  now,
  onAnswered,
  onSignedOut,
}: {
  ask: Ask;
  api: ReviewApi;
  me: Me | null;
  now: number;
  onAnswered: (reply: string) => void;
  onSignedOut: () => void;
}) {
  const [reply, setReply] = useState('');
  const [state, setState] = useState<{ kind: 'idle' | 'sending' | 'late' | 'failed'; detail?: string }>({ kind: 'idle' });
  return (
    <div className="rounded-lg border border-[var(--border)] p-3 flex flex-col gap-2" data-ask={ask.ask_id}>
      <div className="text-xs text-[var(--muted-foreground)]">
        A run asks · run <span className="font-mono">{ask.run_id ?? ask.instance_id ?? 'none'}</span>
        {ask.task_id ? (
          <>
            {' '}
            · task <span className="font-mono">{ask.task_id}</span>
          </>
        ) : null}{' '}
        · {ago(ask.asked_at, now)}
      </div>
      <p className="text-sm whitespace-pre-wrap">{askText(ask)}</p>
      <label className="flex flex-col gap-1 text-xs text-[var(--muted-foreground)]">
        Your answer
        <textarea
          rows={2}
          value={reply}
          onChange={e => setReply(e.target.value)}
          disabled={state.kind === 'sending'}
          className="rounded border border-[var(--border)] bg-[var(--background)] px-2 py-1 text-sm text-[var(--foreground)]"
        />
      </label>
      <div className="flex items-center gap-3">
        <button
          type="button"
          disabled={!reply.trim() || state.kind === 'sending' || state.kind === 'late'}
          onClick={async () => {
            setState({ kind: 'sending' });
            const text = reply.trim();
            const result = await api.replyToAsk(ask.ask_id, text);
            if (result.status === 'replied') onAnswered(text);
            else if (result.status === 'signed_out') onSignedOut();
            else if (result.status === 'conflict')
              setState({
                kind: 'late',
                detail:
                  result.code === 'already_answered'
                    ? `already answered by ${who(result.answered_by, me)}`
                    : 'the run stopped waiting for an answer',
              });
            else setState({ kind: 'failed', detail: result.detail });
          }}
          className="px-3 py-1.5 rounded border border-[var(--border)] text-sm hover:bg-[var(--accent)] disabled:opacity-50"
        >
          Send answer
        </button>
        {state.kind === 'late' && (
          <span className="text-xs text-amber-700" data-ask-status="late">
            Not sent: {state.detail}.
          </span>
        )}
        {state.kind === 'failed' && (
          <span className="text-xs text-red-600" data-ask-status="failed">
            Not sent: {state.detail}
          </span>
        )}
      </div>
    </div>
  );
}
