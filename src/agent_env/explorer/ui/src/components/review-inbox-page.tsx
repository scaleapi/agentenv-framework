import { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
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
import { displayReviewName, humanize } from '../lib/display-name';
import { SignedOut } from './review-identity';
import { pageBody } from './shared';

const defaultApi = createHttpReviewApi();
const tabs = { assigned: 'Assigned to me', decidable: 'All I can decide', done: 'Done' };
type Tab = keyof typeof tabs;

function listDone(api: ReviewApi, group?: string) {
  return api.listReviews({ state: 'done', group, limit: 100 }).catch(error => {
    if (error instanceof Error && error.message.includes('HTTP 422'))
      return api.listReviews({ state: 'continue', group, limit: 100 });
    throw error;
  });
}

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
  const [reviews, setReviews] = useState<ReviewSummary[] | null>(null);
  const [more, setMore] = useState(false);
  const [groups, setGroups] = useState<string[]>([]);
  const [asks, setAsks] = useState<Ask[]>([]);
  const [answered, setAnswered] = useState<{ ask: string; reply: string }[]>([]);
  const [error, setError] = useState('');
  const [signedOut, setSignedOut] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [reload, setReload] = useState(0);
  const done = tab === 'done';

  useEffect(() => {
    let active = true;
    api
      .getMe()
      .then(caller => {
        if (active) setMe(caller);
      })
      .catch(e => {
        if (!active) return;
        if (isSignedOut(e)) setSignedOut(true);
        else setError(String(e));
      });
    return () => {
      active = false;
    };
  }, [api]);

  useEffect(() => {
    if (!me || signedOut) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const [listed, questions] = await Promise.all([
          done
            ? listDone(api, group || undefined)
            : api.listReviews({ assigned_to_me: tab === 'assigned', group: group || undefined, limit: 500 }),
          done ? [] : api.listAsks(),
        ]);
        if (!active) return;
        setReviews(tab === 'decidable' ? decidable(listed.items) : listed.items);
        setMore(listed.has_more);
        if (!group) setGroups(groupsOf(listed.items, me));
        setAsks(questions);
        setError('');
        setNow(Date.now());
      } catch (e) {
        if (!active) return;
        if (isSignedOut(e)) setSignedOut(true);
        else setError(String(e));
      }
      if (active) timer = setTimeout(refresh, 5000);
    };
    void refresh();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [api, me, done, group, tab, reload, signedOut]);

  if (signedOut)
    return (
      <div className={pageBody}>
        <SignedOut what="reviews or questions" />
      </div>
    );
  return (
    <div className={pageBody} data-page="review-inbox">
      <div className="mb-4 flex flex-wrap items-center gap-3 border-b border-neutral-200 pb-3">
        <div className="flex gap-1" role="tablist" aria-label="Which reviews">
          {(Object.keys(tabs) as Tab[]).map(key => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={tab === key}
              data-inbox-tab={key}
              onClick={() => {
                if (key !== tab) {
                  setReviews(null);
                  setTab(key);
                  setGroup('');
                  setAsks([]);
                }
              }}
              className="rounded-md px-3 py-1.5 text-neutral-600 hover:bg-neutral-50 aria-selected:bg-neutral-100 aria-selected:font-medium aria-selected:text-neutral-900"
            >
              {tabs[key]}
            </button>
          ))}
        </div>
        <label className="ml-auto flex items-center gap-2 text-xs text-neutral-600">
          Group
          <select
            value={group}
            onChange={e => {
              setGroup(e.target.value);
              setReviews(null);
            }}
            data-group-filter=""
            className="rounded border border-neutral-200 bg-white px-2 py-1"
          >
            <option value="">Any</option>
            {groups.map(g => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </select>
        </label>
        <button
          aria-label="Refresh reviews"
          onClick={() => setReload(n => n + 1)}
          className="rounded p-1 text-neutral-600 hover:bg-neutral-100"
        >
          <RefreshCw size={14} />
        </button>
      </div>
      {error && (
        <p role="alert" className="text-red-600">
          Could not read reviews. {error}
        </p>
      )}
      <section data-review-count={reviews?.length ?? ''}>
        {!reviews ? (
          !error && 'Loading…'
        ) : !reviews.length ? (
          <p className="py-8 text-center text-neutral-500">
            {done
              ? 'No completed reviews.'
              : tab === 'assigned'
                ? 'No reviews assigned to you or your groups.'
                : 'No reviews awaiting your decision.'}
          </p>
        ) : (
          <div className="overflow-auto rounded-lg border border-neutral-200">
            <table className="w-full text-left text-sm" data-review-list={tab}>
              <thead className="bg-neutral-50 text-xs text-neutral-600">
                <tr>
                  {(done
                    ? ['Review', 'Task', 'Decision', 'Reviewer', 'Decided']
                    : ['Review', 'Task', 'Asked', 'Waiting since', 'Deadline']
                  ).map(h => (
                    <th key={h} className="whitespace-nowrap px-3 py-2 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {reviews.map(r => {
                  const deadline = due(r.deadline, now);
                  return (
                    <tr
                      key={reviewHref(r)}
                      data-review={`${r.instance_id}/${r.step_id}`}
                      className="cursor-pointer border-t border-neutral-200 text-xs hover:bg-neutral-50"
                      onClick={e => {
                        if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) onOpen(r);
                      }}
                    >
                      <td className="px-3 py-3 text-sm font-medium">
                        <a
                          href={reviewHref(r)}
                          onClick={e => {
                            if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) e.preventDefault();
                          }}
                          className="hover:underline"
                        >
                          {displayReviewName(r)}
                        </a>
                      </td>
                      <td className="px-3 py-2" title={r.task_id ?? undefined}>
                        {humanize(r.task_id) || '—'}
                        {r.task_version != null && ` v${r.task_version}`}
                      </td>
                      <td className="px-3 py-2">{done ? humanize(r.verdict || r.state) : askedWho(r)}</td>
                      <td className="whitespace-nowrap px-3 py-2">
                        {done ? who(r.decided_by, me) : ago(r.awaiting_at, now)}
                      </td>
                      <td
                        className={`whitespace-nowrap px-3 py-2 ${!done && deadline.overdue ? 'text-red-600' : ''}`}
                      >
                        {done ? ago(r.decided_at, now) : deadline.text}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {more && (
              <p className="p-3 text-xs text-neutral-500">
                Showing the latest {reviews.length} matching reviews.
              </p>
            )}
          </div>
        )}
      </section>
      {!done && (asks.length > 0 || answered.length > 0) && (
        <section className="mt-6 space-y-3">
          <h2 className="font-medium">Questions from runs</h2>
          {answered.map(a => (
            <p key={a.ask} className="text-xs text-emerald-800" data-ask-answered="">
              You answered “{a.ask}” with “{a.reply}”.
            </p>
          ))}
          {asks.map(ask => (
            <AskCard
              key={ask.ask_id}
              ask={ask}
              api={api}
              me={me}
              now={now}
              onAnswered={reply => {
                setAnswered(prev => [...prev.slice(-4), { ask: askText(ask), reply }]);
                setReload(n => n + 1);
              }}
              onSignedOut={() => setSignedOut(true)}
            />
          ))}
        </section>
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
  const [state, setState] = useState<{ kind: 'idle' | 'sending' | 'late' | 'failed'; detail?: string }>({
    kind: 'idle',
  });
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
