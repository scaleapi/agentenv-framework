import { useCallback, useEffect, useMemo, useState } from 'react';
import { ArrowLeft } from 'lucide-react';
import {
  createHttpReviewApi,
  isSignedOut,
  type DecisionRequest,
  type DecisionView,
  type Me,
  type RecordedDecision,
  type ReviewApi,
  type ReviewPacket,
} from '../lib/review-api';
import { REVIEW_DEFAULT_VIEW, coerceValue, reviewDefaultView } from '../lib/review-default-view';
import {
  ago,
  askedWho,
  collectedUniverses,
  continueLine,
  decisionKey,
  due,
  earlierAttempts,
  earlierRounds,
  earlierVersions,
  editedPaths,
  heldByPacket,
  newDecisionId,
  roundOf,
  sandboxesHeld,
  staticHtml,
  statusAfter,
  viewPath,
  when,
  who,
  type CollectedUniverse,
  type FormStatus,
} from '../lib/review-model';
import type { UniverseFile } from '../lib/universe-files';
import type { DecisionDraft } from '../lib/view-decision';
import { objectContentUrl } from './shared';
import { IdentityBadge, SignedOut } from './review-identity';
import { UniverseFilesView } from './universe-files-view';
import { fetchFileView } from './view-host/file-view';
import { fetchStoredView, useStoredView, type StoredView } from './view-host/stored-view';
import { ViewHost } from './view-host/view-host';

const POLL_MS = 5000;
const defaultApi = createHttpReviewApi();

/** One review, at `/reviews/{instance_id}/{step_id}`: what is asked, of whom and by when, the view the step names (or
 *  the built-in one), what a click records, the earlier rounds, what happened to the decision and to the run. */
export function ReviewPage({
  api = defaultApi,
  instanceId,
  stepId,
  onBack,
}: {
  api?: ReviewApi;
  instanceId: string;
  stepId: string;
  onBack: () => void;
}) {
  const [packet, setPacket] = useState<ReviewPacket | null | undefined>(undefined);
  const [me, setMe] = useState<Me | null>(null);
  const [signedOut, setSignedOut] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [decisionId] = useState(newDecisionId);
  const [status, setStatus] = useState<FormStatus>({ kind: 'open' });
  const [sent, setSent] = useState<DecisionRequest | null>(null);
  const [view, setView] = useState<StoredView | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [seenAtOpen, setSeenAtOpen] = useState<string | null | undefined>(undefined);
  const [tab, setTab] = useState('decision');
  const [visited, setVisited] = useState<Set<string>>(() => new Set(['decision']));

  const refresh = useCallback(async () => {
    try {
      const fresh = await api.getReview(instanceId, stepId);
      setSeenAtOpen(prev => (prev === undefined ? decisionKey(fresh?.decision) : prev));
      setPacket(fresh);
      setLoadError(null);
      setSignedOut(false);
    } catch (e) {
      if (isSignedOut(e)) setSignedOut(true);
      else setLoadError(e instanceof Error ? e.message : String(e));
    }
    setNow(Date.now());
  }, [api, instanceId, stepId]);

  useEffect(() => {
    let cancelled = false;
    api
      .getMe()
      .then(caller => !cancelled && setMe(caller))
      .catch(e => !cancelled && isSignedOut(e) && setSignedOut(true));
    return () => {
      cancelled = true;
    };
  }, [api]);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  const scope = useMemo(() => {
    const files: UniverseFile[] = (packet?.files ?? []).map(f => ({ path: f.path, objectUrl: f.object_url, contentType: f.content_type }));
    return { files, ...earlierVersions(packet?.files ?? []) };
  }, [packet?.files]);

  const universes = useMemo(() => collectedUniverses(packet?.files ?? []), [packet?.files]);
  const html = useMemo(() => staticHtml(packet?.files ?? []), [packet?.files]);
  const tabs = useMemo(
    () => [
      { key: 'decision', label: 'Decision' },
      ...universes.map(u => ({ key: `object:${u.key}`, label: `Object view: ${u.view}` })),
      ...(scope.files.length ? [{ key: 'files', label: `All files (${scope.files.length})` }] : []),
      ...(html.length ? [{ key: 'html', label: 'Static HTML' }] : []),
    ],
    [universes, html, scope.files.length],
  );

  // By content: the page polls, and a fresh packet object must not rebuild the view under the person's hands.
  const builtInKey = packet && !packet.view ? JSON.stringify([packet.label, packet.files, packet.verdicts, packet.form_schema]) : null;
  const builtIn = useMemo(
    () => (packet && !packet.view ? reviewDefaultView(packet) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [builtInKey],
  );
  const viewRef = packet?.view ?? null;
  const filesKey = JSON.stringify(scope.files.map(f => [f.path, f.objectUrl]));
  useEffect(() => {
    if (packet === undefined || packet === null || !viewRef) return;
    let cancelled = false;
    setView({ state: 'loading' });
    const path = viewPath(packet);
    (path ? fetchFileView(path, scope.files) : fetchStoredView(viewRef))
      .then(v => !cancelled && setView(v))
      .catch(e => !cancelled && setView({ state: 'error', error: e instanceof Error ? e.message : String(e) }));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [packet === undefined || packet === null, viewRef, filesKey]);

  if (signedOut)
    return (
      <div className="p-8 flex flex-col gap-4 max-w-6xl" data-page="review">
        <BackLink onBack={onBack} />
        <SignedOut what="review" />
      </div>
    );
  if (packet === undefined)
    return <div className="p-8 text-sm text-[var(--muted-foreground)]">{loadError ? `Could not read the review: ${loadError}` : 'Loading…'}</div>;
  if (packet === null)
    return (
      <div className="p-8 flex flex-col gap-4">
        <BackLink onBack={onBack} />
        <p className="text-sm" data-review-status="not_found">
          There is no review {stepId} for run {instanceId}, or you may not see it.
        </p>
      </div>
    );

  const recorded = status.kind === 'recorded' ? status.decision : packet.decision?.decision_id === decisionId ? packet.decision : null;
  const heldByChange = recorded ? null : heldByPacket(packet, decisionId, seenAtOpen ?? null, me);
  const theirs = !recorded && packet.decision && packet.decision.decision_id !== decisionId ? packet.decision : null;
  const held = status.kind === 'held' ? status : heldByChange;
  const submitHeld =
    recorded !== null
      ? 'Your decision is recorded'
      : held && held.kind === 'held'
        ? held.title
        : status.kind === 'submitting'
          ? 'Recording…'
          : null;

  const resolved: StoredView | null = builtIn
    ? {
        state: 'ready',
        document: builtIn.document,
        identity: { ref: REVIEW_DEFAULT_VIEW, id: REVIEW_DEFAULT_VIEW, source: 'built-in' },
      }
    : view;
  const schema = packet.form_schema?.properties ?? {};

  const send = async (request: DecisionRequest) => {
    setStatus({ kind: 'submitting' });
    setSent(request);
    const result = await api.submitDecision(instanceId, stepId, request);
    const next = statusAfter(result, me);
    if (next.kind === 'signed_out') setSignedOut(true);
    setStatus(next);
    void refresh();
  };

  const submit = (draft: DecisionDraft) => {
    if (resolved?.state !== 'ready') return;
    const identity = resolved.identity;
    const decisionView: DecisionView = {
      ref: identity.ref,
      ...(identity.id ? { id: identity.id } : {}),
      ...(identity.version != null ? { version: identity.version } : {}),
      source: identity.source,
    };
    void send({
      decision_id: decisionId,
      verdict: draft.verdict,
      comment: draft.comment,
      values: Object.fromEntries(Object.entries(draft.values).map(([k, v]) => [k, coerceValue(schema[k], v)])),
      edits: Object.fromEntries(Object.entries(draft.edits).map(([path, text]) => [path, { text }])),
      via: 'page',
      attempt_epoch: packet.attempt_epoch,
      decision_view: decisionView,
    });
  };

  const deadline = due(packet.deadline, now);
  const round = roundOf(packet);
  const rounds = earlierRounds(packet);
  const attempts = earlierAttempts(packet);
  return (
    <div className="p-8 flex flex-col gap-5 max-w-6xl" data-page="review">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <BackLink onBack={onBack} />
        <IdentityBadge me={me} />
      </div>
      <header className="flex flex-col gap-2" data-review-header="">
        <h1 className="text-2xl font-semibold">{packet.label ?? packet.step_id}</h1>
        <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-[var(--muted-foreground)]">
          <span>
            run <span className="font-mono">{packet.run_id ?? packet.instance_id}</span> · step{' '}
            <span className="font-mono">{packet.step_id}</span>
            {packet.task_id ? (
              <>
                {' '}
                · task <span className="font-mono">{packet.task_id}</span>
                {packet.task_version != null ? ` v${packet.task_version}` : ''}
              </>
            ) : null}
          </span>
          <span>asked: {askedWho(packet)}</span>
          <span>waiting {ago(packet.awaiting_at, now)}</span>
          <span className={deadline.overdue ? 'text-red-600 font-medium' : ''}>deadline {deadline.text}</span>
          <span data-run-state="">
            run {packet.run?.status?.toLowerCase() ?? 'not recorded'} · {sandboxesHeld(packet)}
          </span>
          <span data-round={round}>round {round}</span>
        </div>
        {packet.instructions && (
          <p className="text-sm whitespace-pre-wrap rounded-lg bg-[var(--secondary)] p-3" data-instructions="">
            {packet.instructions}
          </p>
        )}
      </header>

      {recorded && (
        <RecordedPanel
          decision={recorded}
          me={me}
          repeated={status.kind === 'recorded' && status.repeated}
          continued={status.kind === 'recorded' ? status.continued : null}
          retrying={status.kind === 'submitting'}
          onRetry={sent ? () => void send(sent) : null}
        />
      )}
      {!recorded && held && held.kind === 'held' && (
        <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm flex flex-col gap-1" data-review-status="held">
          <p className="font-medium text-amber-900">{held.title}</p>
          <p className="text-amber-900/80">{held.detail}</p>
          {theirs && <DecisionLine decision={theirs} me={me} />}
        </div>
      )}
      {status.kind === 'invalid' && (
        <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm" data-review-status="invalid">
          <p className="font-medium text-rose-900">The decision was not recorded: it does not fit the review.</p>
          <ul className="list-disc pl-5 text-rose-900/80">
            {status.problems.map(p => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      )}
      {status.kind === 'failed' && (
        <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm" data-review-status="failed">
          The decision was not recorded ({status.detail}). Sending it again is safe: it is recorded once.
        </div>
      )}
      {builtIn && builtIn.skipped.length > 0 && (
        <p className="text-xs text-amber-700">
          The review asks for {builtIn.skipped.join(', ')}, which the built-in view has no field for.
        </p>
      )}

      <div className="flex flex-col gap-3" data-review-tabs="">
        <div className="flex gap-1 border-b border-[var(--border)] flex-wrap" role="tablist" aria-label="What the review shows">
          {tabs.map(t => (
            <button
              key={t.key}
              type="button"
              role="tab"
              aria-selected={tab === t.key}
              data-review-tab={t.key}
              onClick={() => {
                setTab(t.key);
                setVisited(prev => new Set(prev).add(t.key));
              }}
              className={`px-3 py-1.5 text-sm -mb-px border-b-2 transition-colors ${
                tab === t.key
                  ? 'border-[var(--foreground)] text-[var(--foreground)] font-medium'
                  : 'border-transparent text-[var(--muted-foreground)] hover:text-[var(--foreground)]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        {/* A panel is drawn the first time it is opened and kept after, hidden, so the reviewer's form keeps what they
            entered while they look at the rest. */}
        {tabs
          .filter(t => visited.has(t.key))
          .map(t => (
            <div key={t.key} role="tabpanel" data-review-tab-panel={t.key} style={tab === t.key ? undefined : { display: 'none' }}>
              {t.key === 'decision' ? (
                !resolved || resolved.state === 'loading' ? (
                  <p className="text-sm text-[var(--muted-foreground)]">Loading the view {viewRef}…</p>
                ) : resolved.state === 'error' ? (
                  <div className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm" data-review-status="view-error">
                    {resolved.error}
                  </div>
                ) : (
                  <ViewHost
                    key={`${resolved.identity.ref}@${resolved.identity.version ?? ''}`}
                    document={resolved.document}
                    identity={resolved.identity}
                    mode="review"
                    scope={scope}
                    verdicts={packet.verdicts}
                    initialValues={builtIn?.initialValues}
                    context={{ kind: 'review', instance_id: packet.instance_id, step_id: packet.step_id, label: packet.label, round }}
                    submitHeld={submitHeld}
                    onSubmit={submit}
                  />
                )
              ) : t.key === 'files' ? (
                <UniverseFilesView files={scope.files} previous={scope.previous} edited={scope.edited} title="Files of this round" />
              ) : t.key === 'html' ? (
                <StaticHtmlPanel files={html} />
              ) : (
                <ObjectViewPanel universe={universes.find(u => `object:${u.key}` === t.key)!} />
              )}
            </div>
          ))}
      </div>

      {rounds.length > 0 && (
        <section data-earlier-rounds="">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">Earlier rounds</h2>
          <div className="flex flex-col gap-2">
            {rounds.map(r => (
              <div key={r.instanceId} className="rounded-lg border border-[var(--border)] p-2.5 flex flex-col gap-1" data-earlier-round={r.round}>
                <span className="text-xs text-[var(--muted-foreground)]">
                  round {r.round} · run <span className="font-mono">{r.runId ?? r.instanceId}</span> · {r.files} file{r.files === 1 ? '' : 's'}
                  {r.decision ? '' : ` · ${r.state}, not decided`}
                </span>
                {r.decision && <DecisionLine decision={r.decision} me={me} />}
              </div>
            ))}
          </div>
        </section>
      )}
      {attempts.length > 0 && (
        <section data-earlier-decisions="">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">Earlier attempts of this round</h2>
          <div className="flex flex-col gap-2">
            {attempts.map((d, i) => (
              <DecisionLine key={`${d.decision_id ?? ''}-${d.decided_at ?? i}`} decision={d} me={me} />
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

/** A collected Universe among the review's files that names its view, drawn with that view in object mode over the
 *  Universe's own files: what the data looks like to the plugin that wrote it, beside the reviewer's form. */
function ObjectViewPanel({ universe }: { universe: CollectedUniverse }) {
  const view = useStoredView(universe.view);
  const scope = useMemo(() => ({ files: universe.files }), [universe.files]);
  return (
    <div className="flex flex-col gap-2" data-object-view={universe.key}>
      <p className="text-xs text-[var(--muted-foreground)]">
        The Universe <span className="font-mono">{universe.id}</span> v{universe.version}, collected by{' '}
        <span className="font-mono">{universe.steps.join(', ')}</span>, names the view <span className="font-mono">{universe.view}</span>.
        It decides nothing here.
      </p>
      {!view || view.state === 'loading' ? (
        <p className="text-sm text-[var(--muted-foreground)]">Loading the view {universe.view}…</p>
      ) : view.state === 'error' ? (
        <p className="text-sm text-amber-700">{view.error}. The other tabs still show every file.</p>
      ) : (
        <ViewHost
          document={view.document}
          identity={view.identity}
          mode="object"
          scope={scope}
          context={{ kind: 'universe', id: universe.id, version: universe.version }}
        />
      )}
    </div>
  );
}

/** Each HTML file among the review's files as it is, in a frame with an empty sandbox, served by the object route
 *  under its own policy: it can run nothing and load nothing. */
function StaticHtmlPanel({ files }: { files: ReviewPacket['files'] }) {
  return (
    <div className="flex flex-col gap-4">
      {files.map(f => (
        <section key={`${f.step_id}/${f.path}`} className="flex flex-col gap-1" data-static-html={f.path}>
          <h3 className="text-xs font-mono text-[var(--muted-foreground)]">{f.path}</h3>
          <iframe
            src={objectContentUrl(f.object_url!)}
            title={f.path}
            sandbox=""
            className="w-full h-[480px] rounded border border-[var(--border)] bg-white"
          />
        </section>
      ))}
    </div>
  );
}

function BackLink({ onBack }: { onBack: () => void }) {
  return (
    <button
      type="button"
      onClick={onBack}
      className="flex items-center gap-1.5 text-sm text-[var(--muted-foreground)] hover:text-[var(--foreground)] transition-colors w-fit"
    >
      <ArrowLeft size={14} />
      Reviews
    </button>
  );
}

function RecordedPanel({
  decision,
  me,
  repeated,
  continued,
  retrying,
  onRetry,
}: {
  decision: RecordedDecision;
  me: Me | null;
  repeated: boolean;
  continued: Parameters<typeof continueLine>[0];
  retrying: boolean;
  onRetry: (() => void) | null;
}) {
  const line = continueLine(continued);
  return (
    <div className="rounded-lg border border-emerald-300 bg-emerald-50 p-3 text-sm flex flex-col gap-1.5" data-review-status="recorded">
      <p className="font-medium text-emerald-900">
        Recorded: {decision.verdict ?? decision.state}
        {repeated ? ' (this decision was already recorded; nothing new was written)' : ''}
      </p>
      <DecisionLine decision={decision} me={me} />
      {line && (
        <div
          className={`flex flex-wrap items-center gap-x-3 gap-y-1 text-xs ${line.retry ? 'text-amber-900' : 'text-emerald-900/80'}`}
          data-continue-state={line.state}
        >
          <span className="font-medium">{line.title}.</span>
          <span>{line.detail}</span>
          {line.retry && onRetry && (
            <button
              type="button"
              disabled={retrying}
              onClick={onRetry}
              className="px-2 py-1 rounded border border-amber-400 bg-white text-amber-900 hover:bg-amber-100 disabled:opacity-50"
              data-continue-retry=""
            >
              {retrying ? 'Retrying…' : 'Retry starting the run'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export function DecisionLine({ decision, me }: { decision: RecordedDecision; me: Me | null }) {
  const values = Object.entries(decision.values ?? {});
  const edits = editedPaths(decision);
  const seen = decision.decision_view;
  return (
    <div className="text-xs flex flex-col gap-0.5" data-decision={decision.decision_id ?? ''}>
      <span>
        <span className="font-semibold">{decision.verdict ?? decision.state}</span> by{' '}
        <span className="font-mono">{who(decision.decided_by, me)}</span> at {when(decision.decided_at)} via {decision.via ?? 'an unknown route'}
        {seen ? ` · decided in ${seen.id ?? seen.ref}${seen.version != null ? ` v${seen.version}` : ''}` : ''}
      </span>
      {decision.comment && <span className="whitespace-pre-wrap">“{decision.comment}”</span>}
      {values.length > 0 && (
        <span className="font-mono text-[var(--muted-foreground)] break-all">
          {values.map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(' · ')}
        </span>
      )}
      {edits.length > 0 && <span className="text-[var(--muted-foreground)]">edited {edits.join(', ')}</span>}
    </div>
  );
}
