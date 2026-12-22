import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Popover } from '@radix-ui/themes';
import { ChevronDown, ChevronRight, PanelRight } from 'lucide-react';
import {
  createHttpReviewApi,
  isSignedOut,
  type DecisionRequest,
  type DecisionView,
  type JsonSchema,
  type Me,
  type RecordedDecision,
  type ReviewApi,
  type ReviewPacket,
} from '../lib/review-api';
import { REVIEW_DEFAULT_VIEW, coerceValue, reviewFields, verdictTitle, type ReviewField } from '../lib/review-default-view';
import {
  askedWho,
  collectedUniverses,
  continueLine,
  decisionKey,
  due,
  earlierAttempts,
  earlierRounds,
  earlierVersions,
  editablePaths,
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
import { readObjectText } from '../lib/text-preview';
import type { UniverseFile } from '../lib/universe-files';
import type { DecisionDraft } from '../lib/view-decision';
import { objectContentUrl } from './shared';
import { IdentityBadge, SignedOut } from './review-identity';
import { UniverseFilesView } from './universe-files-view';
import { fetchFileView } from './view-host/file-view';
import { fetchStoredView, useStoredView, type StoredView } from './view-host/stored-view';
import { coerceValues, useReviewDraft } from '../hooks/useReviewDraft';
import { validateFormValues } from '../lib/review-schema-validate';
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
  const [now, setNow] = useState(() => Date.now());
  const [seenAtOpen, setSeenAtOpen] = useState<string | null | undefined>(undefined);
  const refresh = useCallback(async () => {
    try {
      const fresh = await api.getReview(instanceId, stepId);
      setSeenAtOpen(prev => (prev === undefined ? decisionKey(fresh?.decision) : prev));
      setPacket(previous => {
        if (!fresh || !previous) return fresh;
        // A poll with the same files must preserve the current document's read budget.
        return {
          ...fresh,
          files: JSON.stringify(previous.files) === JSON.stringify(fresh.files) ? previous.files : fresh.files,
          form_schema: JSON.stringify(previous.form_schema) === JSON.stringify(fresh.form_schema) ? previous.form_schema : fresh.form_schema,
        };
      });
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

  if (signedOut)
    return (
      <div className="p-4 flex flex-col gap-4" data-page="review">
        <BackLink onBack={onBack} />
        <SignedOut what="review" />
      </div>
    );
  if (packet === undefined)
    return <div className="p-4 text-sm text-[var(--muted-foreground)]">{loadError ? `Could not read the review: ${loadError}` : 'Loading…'}</div>;
  if (packet === null)
    return (
      <div className="p-4 flex flex-col gap-4">
        <BackLink onBack={onBack} />
        <p className="text-sm" data-review-status="not_found">
          There is no review {stepId} for run {instanceId}, or you may not see it.
        </p>
      </div>
    );

  return (
    <ReviewAttempt key={JSON.stringify([instanceId, stepId, packet.attempt_epoch])} packet={packet} api={api} me={me} now={now}
      seenAtOpen={seenAtOpen ?? null} onBack={onBack} refresh={refresh} onSignedOut={() => setSignedOut(true)} />
  );
}

function ReviewAttempt({ packet, api, me, now, seenAtOpen, onBack, refresh, onSignedOut }: {
  packet: ReviewPacket;
  api: ReviewApi;
  me: Me | null;
  now: number;
  seenAtOpen: string | null;
  onBack: () => void;
  refresh: () => Promise<void>;
  onSignedOut: () => void;
}) {
  const { instance_id: instanceId, step_id: stepId } = packet;
  const [decisionId] = useState(newDecisionId);
  const [status, setStatus] = useState<FormStatus>({ kind: 'open' });
  const [sent, setSent] = useState<DecisionRequest | null>(null);
  const [view, setView] = useState<StoredView | null>(null);
  const [railOpen, setRailOpen] = useState(true);
  const [plugin, setPlugin] = useState(false);

  const scope = useMemo(() => {
    const files: UniverseFile[] = (packet.files ?? []).map(f => ({ path: f.path, objectUrl: f.object_url, contentType: f.content_type }));
    return { files, ...earlierVersions(packet.files ?? []) };
  }, [packet.files]);

  const universes = useMemo(() => collectedUniverses(packet.files ?? []), [packet.files]);
  const hasHtml = useMemo(() => staticHtml(packet.files ?? []).some(f => !f.path.startsWith('view/')), [packet.files]);
  const form = useMemo(() => reviewFields(packet.form_schema ?? null), [packet.form_schema]);
  const hasSchema = form.fields.length + form.skipped.length > 0;
  const useCustom = packet.view && packet.view !== REVIEW_DEFAULT_VIEW && (!hasHtml || !hasSchema || form.skipped.length > 0);
  const viewRef = useCustom ? packet.view : null;
  const filesKey = JSON.stringify(scope.files.map(f => [f.path, f.objectUrl]));
  useEffect(() => {
    if (!viewRef) return;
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
  }, [viewRef, filesKey]);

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

  const editor = useReviewDraft(api, packet, form.initialValues, packet.state === 'awaiting' && !submitHeld);

  const send = async (request: DecisionRequest) => {
    setStatus({ kind: 'submitting' });
    setSent(request);
    await editor.flush();
    const result = await api.submitDecision(instanceId, stepId, request);
    const next = statusAfter(result, me);
    if (next.kind === 'signed_out') onSignedOut();
    setStatus(next);
    void refresh();
  };

  const requestFor = (draft: DecisionDraft, decisionView: DecisionView): DecisionRequest => ({
    decision_id: decisionId,
    verdict: draft.verdict,
    comment: draft.comment,
    values: coerceValues(packet.form_schema, draft.values),
    edits: Object.fromEntries(Object.entries(draft.edits).map(([path, text]) => [path, { text }])),
    via: 'page',
    attempt_epoch: packet.attempt_epoch,
    decision_view: decisionView,
  });

  const submit = (request: DecisionRequest) => {
    if (submitHeld) return;
    const problems = validateFormValues(packet.form_schema, request.values);
    if (problems.length) return setStatus({ kind: 'invalid', problems });
    void send(request);
  };

  const round = roundOf(packet);
  const notices = (
    <>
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
        <div role="alert" className="rounded-md border border-amber-300 bg-amber-50 p-2.5 text-xs flex flex-col gap-1" data-review-status="held">
          <p className="font-medium text-amber-900">{held.title}</p>
          <p className="text-amber-900/80">{held.detail}</p>
          {theirs && <DecisionLine decision={theirs} me={me} />}
        </div>
      )}
      {status.kind === 'invalid' && (
        <div role="alert" className="rounded-md border border-rose-300 bg-rose-50 p-2.5 text-xs" data-review-status="invalid">
          <p className="font-medium text-rose-900">The decision was not recorded: it does not fit the review.</p>
          <ul className="list-disc pl-5 text-rose-900/80">
            {status.problems.map(p => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      )}
      {status.kind === 'failed' && (
        <div role="alert" className="rounded-md border border-rose-300 bg-rose-50 p-2.5 text-xs" data-review-status="failed">
          The decision was not recorded ({status.detail}). Sending it again is safe: it is recorded once.
        </div>
      )}
    </>
  );

  const showPlugin = universes.length > 0 && plugin;
  const workspace = (custom: ReactNode, summary: ReactNode, ready: boolean) => {
    const customRail = !!summary && (hasHtml || (!hasSchema && scope.files.length > 0));
    const customStage = !!custom && !customRail && !hasHtml;
    return (
      <div className="flex flex-col h-full min-h-0" data-page="review">
        <header className="h-11 min-h-[44px] shrink-0 border-b border-[var(--border-subtle)] px-4 flex items-center justify-between gap-3" data-review-header="">
          <div className="flex items-center min-w-0 gap-2 text-[13px]">
            <BackLink onBack={onBack} />
            <span className="text-[var(--muted-foreground)]">/</span>
            <h1 className="font-medium truncate">{packet.label ?? packet.step_id}</h1>
            <span className={badge} data-round={round}>Round {round}</span>
            {packet.state === 'awaiting' && !packet.sandboxes?.length && (
              <span className={badge} data-run-state="">Paused · 0 sandboxes</span>
            )}
          </div>
          <div className="flex items-center gap-2 text-xs shrink-0">
            {universes.length > 0 && (
              <div className="flex p-0.5 rounded-md border border-[var(--border-subtle)] bg-[var(--background-tertiary)]">
                <button type="button" className={segment} aria-pressed={!showPlugin} onClick={() => setPlugin(false)}>Artifact</button>
                <button type="button" className={segment} aria-pressed={showPlugin} onClick={() => setPlugin(true)}>Plugin view</button>
              </div>
            )}
            <ReviewDetails packet={packet} me={me} now={now} />
            <button type="button" title="Toggle review decision" aria-expanded={railOpen} onClick={() => setRailOpen(open => !open)}
              className="p-1.5 rounded hover:bg-[var(--accent)]"><PanelRight size={16} /></button>
          </div>
        </header>
        <div className="flex flex-1 min-h-0 overflow-hidden">
          <div className="flex-1 min-w-0 min-h-0 flex flex-col">
            <div className={showPlugin ? 'hidden' : 'flex-1 min-w-0 min-h-0 flex flex-col'}>
              {customStage ? (
                <div className="flex-1 overflow-auto">{custom}</div>
              ) : scope.files.length ? (
                <UniverseFilesView files={scope.files} previous={scope.previous.length || round > 1 ? scope.previous : undefined}
                  edited={scope.edited} initialTreeOpen={!hasHtml}
                  reviewDraft={ready && !summary && hasHtml && !showPlugin ? editor.preview : undefined} />
              ) : (
                <pre className="overflow-auto p-4 whitespace-pre-wrap text-sm">
                  {packet.upstream?.response != null ? String(packet.upstream.response)
                    : Object.keys(packet.upstream ?? {}).length ? JSON.stringify(packet.upstream, null, 2) : 'No files attached.'}
                </pre>
              )}
            </div>
            {showPlugin && (
              <div className="flex-1 min-h-0 overflow-auto">
                {universes.map(u => <ObjectViewPanel key={u.key} universe={u} />)}
              </div>
            )}
          </div>
          <aside aria-label="Review Decision" className={`w-[356px] max-w-full shrink-0 border-l border-[var(--border-subtle)] bg-[var(--background)] flex-col min-h-0 ${railOpen ? 'flex' : 'hidden'}`}>
            <div className="px-4 py-3 border-b border-[var(--border-subtle)] shrink-0">
              <h2 className="text-[13px] font-semibold">Review Decision</h2>
              {packet.instructions && <p className="mt-1 text-xs leading-5 whitespace-pre-wrap max-h-[18vh] overflow-y-auto text-[var(--muted-foreground)]" data-instructions="">{packet.instructions}</p>}
            </div>
            <ReviewRail packet={packet} files={scope.files} form={form} editor={editor} interactive={hasHtml}
              held={submitHeld} status={status.kind} notices={notices} summary={summary} ready={ready}
              custom={customRail || (!ready && hasHtml) ? custom : null}
              requestFor={draft => requestFor(draft, { ref: REVIEW_DEFAULT_VIEW, id: REVIEW_DEFAULT_VIEW, source: 'built-in' })}
              submit={submit} />
          </aside>
        </div>
      </div>
    );
  };

  if (!viewRef) return workspace(null, null, true);
  if (view?.state !== 'ready') {
    const message = view?.state === 'error'
      ? <p className="p-3 text-xs text-rose-700" data-review-status="view-error">{view.error}</p>
      : <p className="p-3 text-xs text-[var(--muted-foreground)]">Loading view…</p>;
    return workspace(message, null, false);
  }
  return (
    <ViewHost compact key={`${view.identity.ref}@${view.identity.version ?? ''}:${packet.attempt_epoch}`}
      document={view.document} identity={view.identity} mode="review" scope={scope} verdicts={packet.verdicts}
      context={{ kind: 'review', instance_id: packet.instance_id, step_id: packet.step_id, label: packet.label, round }}
      submitHeld={submitHeld} onSubmit={draft => submit(requestFor(draft, view.identity))} renderReview={workspace} />
  );
}

const badge = 'shrink-0 rounded-full border border-[var(--border-subtle)] px-2 py-0.5 text-[11px] text-[var(--muted-foreground)]';
const segment = 'rounded px-2 py-0.5 text-[var(--muted-foreground)] aria-pressed:bg-[var(--background)] aria-pressed:text-[var(--foreground)] aria-pressed:shadow-sm';

function BackLink({ onBack }: { onBack: () => void }) {
  return <button type="button" onClick={onBack} className="text-[var(--muted-foreground)] hover:text-[var(--foreground)]">Reviews</button>;
}

function ReviewDetails({ packet, me, now }: { packet: ReviewPacket; me: Me | null; now: number }) {
  const deadline = due(packet.deadline, now);
  const rounds = earlierRounds(packet);
  const attempts = earlierAttempts(packet);
  return (
    <Popover.Root>
      <Popover.Trigger>
        <button type="button" className="flex items-center gap-1 px-2 py-1 rounded hover:bg-[var(--accent)]">Details <ChevronDown size={13} /></button>
      </Popover.Trigger>
      <Popover.Content align="end" size="2" style={{ width: 420, maxHeight: '75vh', overflowY: 'auto' }}>
        <div className="flex flex-col gap-3 text-xs break-words">
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2">
            <dt>Run</dt><dd className="font-mono">{packet.run_id ?? packet.instance_id}</dd>
            <dt>Step</dt><dd className="font-mono">{packet.step_id}</dd>
            <dt>Task</dt><dd className="font-mono">{packet.task_id ?? 'None'}{packet.task_version != null && ` v${packet.task_version}`}</dd>
            <dt>Asked of</dt><dd>{askedWho(packet)}</dd>
            <dt>Waiting since</dt><dd>{when(packet.awaiting_at)}</dd>
            <dt>Deadline</dt><dd className={deadline.overdue ? 'text-rose-700' : ''}>{packet.deadline ? `${when(packet.deadline)} · ${deadline.text}` : 'None'}</dd>
            <dt>Run status</dt><dd>{packet.run?.status ?? 'Unknown'} · {sandboxesHeld(packet)}</dd>
            <dt>Signed in as</dt><dd><IdentityBadge me={me} /></dd>
          </dl>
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
      </Popover.Content>
    </Popover.Root>
  );
}

function ObjectViewPanel({ universe }: { universe: CollectedUniverse }) {
  const view = useStoredView(universe.view);
  return (
    <div data-object-view={universe.key}>
      {!view || view.state === 'loading' ? (
        <p className="p-3 text-xs text-[var(--muted-foreground)]">Loading view…</p>
      ) : view.state === 'error' ? (
        <p className="p-3 text-xs text-amber-700">{view.error}</p>
      ) : (
        <ViewHost compact document={view.document} identity={view.identity} mode="object" scope={{ files: universe.files }}
          context={{ kind: 'universe', id: universe.id, version: universe.version }} />
      )}
    </div>
  );
}

const inputStyle = 'w-full px-2.5 py-2 rounded-md border border-[var(--border)] bg-[var(--background)] text-xs leading-5 focus:outline-none focus:ring-1 focus:ring-[var(--foreground)]';

function summarizeValues(values: Record<string, unknown>, keys = Object.keys(values)) {
  return keys.map(key => {
    const value = values[key];
    if (Array.isArray(value)) return `${value.length} ${key}`;
    if (value && typeof value === 'object') return `${Object.keys(value).length} ${key}`;
    if (value === undefined) return `0 ${key}`;
    return `${key}=${String(value).slice(0, 40)}`;
  }).join(' · ');
}

function ReviewRail({ packet, files, form, held, status, notices, summary, ready, custom, editor, interactive, requestFor, submit }: {
  packet: ReviewPacket;
  files: UniverseFile[];
  form: ReturnType<typeof reviewFields>;
  held: string | null;
  status: FormStatus['kind'];
  notices: ReactNode;
  summary: ReactNode;
  ready: boolean;
  custom: ReactNode;
  interactive: boolean;
  editor: ReturnType<typeof useReviewDraft>;
  requestFor: (draft: DecisionDraft) => DecisionRequest;
  submit: (request: DecisionRequest) => void;
}) {
  const { draft, update } = editor;
  const { values, edits, comment } = draft;
  const [expanded, setExpanded] = useState(false);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (status === 'recorded' || status === 'invalid' || status === 'failed' || (held && status !== 'submitting'))
      body.current?.scrollTo(0, 0);
  }, [held, status]);
  const builtIn = ready && !summary;
  const errors = useMemo(() => validateFormValues(packet.form_schema, values), [packet.form_schema, values]);
  const disabled = held ?? (editor.loading ? 'Loading draft…' : errors[0]);
  const requests = builtIn ? packet.verdicts.map(verdict => requestFor({ ...draft, verdict })) : [];
  const recording = [
    summarizeValues(values),
    comment && 'comment',
    Object.keys(edits).length > 0 && `${Object.keys(edits).length} edited`,
  ].filter(Boolean).join(' · ') || 'Verdict only';
  return (
    <>
      <div ref={body} className="flex-1 min-h-0 overflow-y-auto px-4 py-3 flex flex-col gap-4">
        {notices}
        {custom}
        {builtIn && (
          <fieldset disabled={!!held || editor.loading} className="flex flex-col gap-4 min-w-0" data-view-host="" data-view-state="drawn">
            <span className="sr-only" data-view-identity="">{REVIEW_DEFAULT_VIEW}</span>
            {form.skipped.length > 0 && (interactive ? (
              <div className="text-xs leading-5 text-neutral-500">
                <p>Managed by interactive view</p>
                <p className="break-words text-neutral-700">{summarizeValues(values, form.skipped)}</p>
              </div>
            ) : <p className="text-xs text-amber-700">Unsupported fields: {form.skipped.join(', ')}</p>)}
            {form.fields.map(field => {
              const schema = packet.form_schema!.properties![field.name]!;
              return (
                <Question key={field.name} field={field} schema={schema} value={values[field.name]}
                  required={!!packet.form_schema?.required?.includes(field.name)}
                  onChange={v => update({ values: { [field.name]: coerceValue(schema, v) } })} />
              );
            })}
            {editablePaths(packet).map(path => {
              const url = files.find(f => f.path === path)?.objectUrl;
              return <InlineEditor key={`${path}:${url}`} path={path} objectUrl={url} edit={edits[path]}
                onEdit={text => {
                  const next = { ...edits };
                  if (text === undefined) delete next[path];
                  else next[path] = text;
                  update({ edits: next });
                }} />;
            })}
            <label className="flex flex-col gap-1.5 text-xs font-medium">
              Comment
              <textarea rows={3} value={comment} onChange={e => update({ comment: e.target.value })} className={`${inputStyle} font-normal`}
                placeholder="Add a note for the run record (optional)" />
            </label>
          </fieldset>
        )}
      </div>
      {ready && (
        <footer className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--background-tertiary)] px-4 py-3 flex flex-col gap-2.5">
          {summary}
          {builtIn && !held && editor.status && (
            <span role="status" className="text-[11px] text-neutral-500">{editor.status}</span>
          )}
          {builtIn && !held && !editor.loading && errors.length > 0 && (
            <p className="line-clamp-2 text-xs leading-4 text-amber-800 break-words" role="status">{errors[0]}</p>
          )}
          {builtIn && (
            <details data-recording-summary="" className="group min-w-0 text-xs text-neutral-600"
              onToggle={event => setExpanded(event.currentTarget.open)}>
              <summary className="flex cursor-pointer items-center gap-1 hover:text-neutral-900">
                <ChevronRight size={13} className="shrink-0 group-open:rotate-90" />
                <span className="truncate">Recording: {recording}</span>
              </summary>
              {expanded && <div className="mt-2 max-h-[28vh] overflow-auto">
                {requests.map(request => (
                  <div key={request.verdict}>
                    {requests.length > 1 && <p className="py-1 font-medium">{verdictTitle(request.verdict)}</p>}
                    <pre className="whitespace-pre-wrap break-all font-mono text-[11px]">{JSON.stringify(request, null, 2)}</pre>
                  </div>
                ))}
              </div>}
            </details>
          )}
          {builtIn && (
            <div className="flex flex-wrap gap-2">
              {requests.map(request => {
                const { verdict } = request;
                const primary = verdict === 'approve' || (packet.verdicts.length === 1 && verdict !== 'reject');
                return (
                  <button key={verdict} type="button" disabled={!!disabled} data-submit={verdict} title={disabled ?? 'Records ' + verdict}
                    onClick={event => {
                      if (!event.nativeEvent.isTrusted) return;
                      submit(request);
                    }}
                    className={`flex-1 rounded-md border px-3 py-2 font-medium text-xs disabled:cursor-not-allowed disabled:opacity-50 ${
                      primary ? 'border-emerald-800 bg-emerald-800 text-white hover:bg-emerald-900'
                        : verdict === 'reject' ? 'border-rose-200 bg-[var(--background)] text-rose-700 hover:bg-rose-50'
                        : 'border-[var(--border)] bg-[var(--background)] hover:bg-[var(--accent)]'
                    }`}>
                    {verdictTitle(verdict)}
                  </button>
                );
              })}
            </div>
          )}
        </footer>
      )}
    </>
  );
}

function Question({ field, schema, value, required, onChange }: {
  field: ReviewField;
  schema: JsonSchema;
  value: unknown;
  required: boolean;
  onChange: (value: unknown) => void;
}) {
  const { name, label } = field;
  const text = value == null || typeof value === 'object' ? '' : String(value);
  const title = <span className="font-medium">{label}{required && ' *'}</span>;
  const description = schema.description && <span className="text-[var(--muted-foreground)] leading-4">{schema.description}</span>;
  if (field.type === 'choice') {
    const selected = Array.isArray(value) ? value.filter(v => typeof v !== 'object').map(String) : [];
    return (
      <fieldset className="text-xs min-w-0">
        <legend className="mb-1">{title}</legend>
        {description}
        <div className="mt-1 flex flex-wrap gap-1.5">
          {field.options.map(option => (
            <label key={option} className="cursor-pointer">
              <input className="peer sr-only" type={field.multiple ? 'checkbox' : 'radio'} name={name} value={option}
                checked={field.multiple ? selected.includes(option) : value !== undefined && text === option}
                onChange={event => {
                  if (!field.multiple) return onChange(option);
                  const choices = new Set(selected);
                  if (event.target.checked) choices.add(option);
                  else choices.delete(option);
                  onChange(field.options.filter(o => choices.has(o)));
                }} />
              <span className="inline-flex justify-center min-w-8 rounded-md border border-[var(--border)] px-3 py-1.5 hover:bg-[var(--accent)] peer-focus-visible:ring-2 peer-checked:bg-[var(--foreground)] peer-checked:text-[var(--background)]">
                {option}
              </span>
            </label>
          ))}
        </div>
      </fieldset>
    );
  }
  if (field.kind === 'boolean') return (
    <label className="flex items-center justify-between gap-2 text-xs cursor-pointer">
      <span className="flex flex-col gap-1">{title}{description}</span>
      <input type="checkbox" name={name} className="peer sr-only" checked={value === true} onChange={e => onChange(e.target.checked)} />
      <span className="shrink-0 w-8 rounded-full p-0.5 bg-neutral-300 peer-checked:bg-emerald-800 peer-focus-visible:ring-2">
        <span className={`block h-4 w-4 rounded-full bg-white transition-transform ${value === true ? 'translate-x-3' : ''}`} />
      </span>
    </label>
  );
  const numeric = field.kind === 'number';
  return (
    <label className="flex flex-col gap-1.5 text-xs">
      {title}{description}
      {field.kind === 'multiline'
        ? <textarea className={inputStyle} rows={3} name={name} value={text} maxLength={schema.maxLength} onChange={e => onChange(e.target.value)} />
        : <input className={inputStyle} name={name} type={numeric ? 'number' : 'text'} min={schema.minimum} max={schema.maximum}
            maxLength={schema.maxLength} value={text} onChange={e => onChange(numeric ? (e.target.value === '' ? null : e.target.valueAsNumber) : e.target.value)} />}
    </label>
  );
}

function InlineEditor({ path, objectUrl, edit, onEdit }: {
  path: string;
  objectUrl?: string | null;
  edit?: string;
  onEdit: (text: string | undefined) => void;
}) {
  const [opened, setOpened] = useState(false);
  const [original, setOriginal] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!opened || !objectUrl) return;
    let cancelled = false;
    readObjectText(objectContentUrl(objectUrl), 1024 * 1024)
      .then(read => {
        if (cancelled) return;
        if (read.cutChars) setError('This file is too large to edit here.');
        else setOriginal(read.text);
      })
      .catch(e => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [opened, objectUrl]);
  return (
    <details className="text-xs" onToggle={event => { if (event.currentTarget.open) setOpened(true); }}>
      <summary className="cursor-pointer font-medium break-words">
        Edit {path} (optional) {edit !== undefined && <span className={badge}>(edited)</span>}
      </summary>
      {!objectUrl || error ? <p className="mt-2 text-amber-700">{error ?? 'File unavailable.'}</p> : (
        <textarea aria-label={`Edit ${path}`} rows={8} className={`${inputStyle} mt-2 font-mono`} readOnly={original === null}
          value={edit ?? original ?? ''} placeholder={original === null ? 'Loading…' : undefined}
          onChange={e => onEdit(e.target.value === original ? undefined : e.target.value)} />
      )}
    </details>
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
    <div className="rounded-md border border-emerald-300 bg-emerald-50 p-2.5 text-xs flex flex-col gap-1.5" data-review-status="recorded">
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
              onClick={event => { if (event.nativeEvent.isTrusted) onRetry(); }}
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
