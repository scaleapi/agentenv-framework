import { useEffect, useState } from 'react';
import Link from 'next/link';
import { SearchBox, UniverseLink, pageBody, quietButton, pageToPath, pill, breadcrumb } from './shared';
import { StageStrip, workflowData } from './workflows-page';
import { firstText, humanize, record } from '../lib/display-name';
import { rolloutHash } from './rollout-deep-link';
import { reviewPath } from '../lib/review-api';

type Task = { task_id: string; title?: string; version?: number; visible_artifact_id?: string };
type Decision = {
  step_id: string;
  verdict?: string;
  decided_by?: string;
  comment?: string;
  decided_at?: string;
};
type Round = {
  instance_id: string;
  task_id: string;
  task_version?: number;
  round: number;
  status: string;
  error?: string;
  decisions?: Decision[];
  built?: string[];
  waiting?: { step_id?: string; label?: string; kind?: string };
};
type Run = {
  launch_id?: string;
  run_id?: string;
  workflow_run_id?: string;
  workflow?: string;
  title?: string;
  workflow_title?: string;
  state: string;
  created_at?: string;
  source_universe?: { id: string; version?: number; title?: string };
  spend_usd?: number;
  sandboxes_kept?: number;
  review_url?: string;
  waiting_label?: string;
  registered_tasks?: Task[];
  inputs?: Record<string, unknown>;
  runs?: Round[];
  stages?: { id: string; label: string; status: string }[];
  summary?: string[];
  error?: string;
  launched_by?: { id?: string };
};
const statuses: Record<string, string> = {
  waiting: 'Waiting for review',
  starting: 'Starting',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  rejected: 'Rejected',
  canceled: 'Canceled',
  cancelled: 'Canceled',
};
const active = (run: Run) => ['running', 'starting', 'waiting'].includes(run.state);
const runId = (run: Run) => firstText(run.launch_id, run.run_id, run.workflow_run_id);
const timestamp = (date?: string) =>
  date ? new Date(date).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : '—';

function useRuns(ref?: string) {
  const [items, setItems] = useState<Run[] | null>(null);
  const [error, setError] = useState('');
  const [titles, setTitles] = useState<Record<string, string | undefined>>({});
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    workflowData<{ items: { name: string; title?: string }[] }>('', controller.signal)
      .then(response => setTitles(Object.fromEntries((response?.items ?? []).map(w => [w.name, w.title]))))
      .catch(() => {});
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let polling = false;
    async function load() {
      try {
        const signal = controller.signal;
        const detail = ref ? await workflowData<Run>(`/runs/${encodeURIComponent(ref)}`, signal) : null;
        const rows = ref
          ? detail
            ? [detail]
            : []
          : ((await workflowData<{ items: Run[] }>('/runs', signal))?.items ?? []);
        if (signal.aborted) return;
        setItems(rows);
        setError('');
        polling = rows.some(active);
      } catch (e) {
        if (controller.signal.aborted) return;
        setError(e instanceof Error ? e.message : 'Could not load runs.');
      }
      if (polling) timer = setTimeout(load, 5000);
    }
    void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [ref, reload]);
  const title = (run: Run) =>
    firstText(
      run.workflow_title,
      run.title,
      titles[run.workflow ?? ''],
      humanize(run.workflow),
      'Workflow run',
    );
  const message = error ? (
    <p role="alert">
      {error}{' '}
      <button className={quietButton} onClick={() => setReload(n => n + 1)}>
        Retry
      </button>
    </p>
  ) : !items ? (
    'Loading…'
  ) : !items.length ? (
    ref ? (
      'Run unavailable.'
    ) : (
      'No runs available.'
    )
  ) : null;
  return { items, title, message };
}

function Status({ run }: { run: Run }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className={pill}>
        <span
          className={`h-1.5 w-1.5 rounded-full ${run.state === 'completed' ? 'bg-emerald-600' : run.state === 'failed' ? 'bg-red-600' : run.state === 'waiting' ? 'bg-amber-500' : 'bg-neutral-500'}`}
        />
        {statuses[run.state] || humanize(run.state)}
      </span>
      {run.state === 'waiting' && run.sandboxes_kept === 0 && (
        <span className={pill}>Paused · 0 sandboxes</span>
      )}
    </div>
  );
}

function reviewLink(run: Run) {
  if (run.review_url) {
    try {
      const path = new URL(run.review_url, window.location.origin).pathname;
      if (/^\/reviews\/[^/]+\/[^/]+\/?$/.test(path)) return path;
    } catch {}
  }
  const round = run.runs?.find(r => r.waiting?.kind === 'review' && r.waiting.step_id);
  return round?.waiting?.step_id ? reviewPath(round.instance_id, round.waiting.step_id) : '/reviews';
}

function Action({ run, detail = false }: { run: Run; detail?: boolean }) {
  if (run.state === 'waiting')
    return (
      <Link
        shallow
        className="inline-flex shrink-0 whitespace-nowrap rounded bg-neutral-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-700"
        href={reviewLink(run)}
      >
        {detail ? 'Review candidates' : 'Review'}
      </Link>
    );
  const task = run.registered_tasks?.[0];
  return task ? (
    <Link shallow href={pageToPath('task-detail', task.task_id)} className={quietButton}>
      {detail ? 'Open registered Task' : 'Open Task'}
    </Link>
  ) : null;
}

const spend = (run: Run) => (run.spend_usd == null ? '—' : '$' + run.spend_usd.toFixed(2));

export function RunsPage() {
  const { items, title, message } = useRuns();
  const [query, setQuery] = useState('');
  const [state, setState] = useState('');
  const filtered = items?.filter(
    run =>
      (!state || statuses[run.state] === state) &&
      [
        title(run),
        run.workflow,
        runId(run),
        run.source_universe?.id,
        run.source_universe?.title,
        run.waiting_label,
        statuses[run.state],
      ]
        .join(' ')
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  );
  return (
    <section className={pageBody}>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <h1 className="mr-auto text-lg font-semibold">Runs</h1>
        <select
          value={state}
          onChange={e => setState(e.target.value)}
          aria-label="Run status"
          className="h-8 rounded-md border border-neutral-200 bg-white px-2 text-xs"
        >
          <option value="">All statuses</option>
          {[...new Set(Object.values(statuses))].map(s => (
            <option key={s}>{s}</option>
          ))}
        </select>
        <SearchBox label="Search runs" value={query} onChange={setQuery} />
      </div>
      {message}
      {filtered?.length ? (
        <div className="overflow-auto rounded-lg border border-neutral-200">
          <table className="w-full text-left text-xs text-neutral-600">
            <thead className="bg-neutral-50">
              <tr>
                {['Workflow', 'Status', 'Source Universe', 'Spend', 'Started', ''].map(h => (
                  <th key={h} className="whitespace-nowrap px-3 py-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filtered.map(run => (
                <tr key={runId(run)} className="border-t border-neutral-200 hover:bg-neutral-50">
                  <td className="px-3 py-4">
                    <Link
                      shallow
                      href={pageToPath('run-detail', runId(run))}
                      className="text-sm font-medium text-neutral-900 hover:underline"
                    >
                      {title(run)}
                    </Link>
                  </td>
                  <td className="px-3">
                    <Status run={run} />
                  </td>
                  <td className="max-w-52 px-3">
                    {run.source_universe ? <UniverseLink source={run.source_universe} /> : '—'}
                  </td>
                  <td className="px-3 tabular-nums">{spend(run)}</td>
                  <td className="whitespace-nowrap px-3">{timestamp(run.created_at)}</td>
                  <td className="px-3 text-right">
                    <Action run={run} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        !message && <p>No matching runs.</p>
      )}
    </section>
  );
}

function inputText(value: unknown): string {
  if (Array.isArray(value)) return value.map(inputText).join(', ') || 'None';
  if (value && typeof value === 'object')
    return firstText(record(value).title, record(value).name, record(value).id, 'See Details');
  return typeof value === 'boolean' ? (value ? 'Yes' : 'No') : String(value ?? '—');
}

function Timeline({ run }: { run: Run }) {
  const rounds = run.runs ?? [];
  return (
    <section>
      <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-neutral-500">Timeline</h2>
      <ol className="ml-1 space-y-3 border-l border-neutral-200 pl-4 text-neutral-600">
        {rounds.length ? (
          <>
            <li>
              {run.launched_by?.id ? `${run.launched_by.id} started this workflow` : 'Workflow started'}
              {run.created_at && ` on ${timestamp(run.created_at)}`}.
            </li>
            {rounds.map(round => (
              <li key={round.instance_id} className="space-y-1">
                {round.decisions?.map((d, i) => (
                  <div key={i}>
                    <Link
                      shallow
                      className="font-medium text-neutral-900 hover:underline"
                      href={reviewPath(round.instance_id, d.step_id)}
                    >
                      {humanize(d.verdict) || 'Review recorded'}
                    </Link>
                    {d.decided_by && ` by ${d.decided_by}`}
                    {d.decided_at && ` · ${timestamp(d.decided_at)}`}
                    {d.comment && <p className="whitespace-pre-wrap">“{d.comment}”</p>}
                  </div>
                ))}
                <p>
                  Round {round.round}{' '}
                  {round.waiting
                    ? `is waiting for ${round.waiting.label || 'review'}`
                    : `is ${round.status.toLowerCase()}`}
                  .
                </p>
                {round.error && <p className="text-red-700">{round.error}</p>}
              </li>
            ))}
          </>
        ) : (
          run.summary?.map((line, i) => <li key={i}>{line}</li>)
        )}
        {run.error && (rounds.length > 0 || !run.summary?.includes(run.error)) && (
          <li className="text-red-700">{run.error}</li>
        )}
      </ol>
    </section>
  );
}

function Outputs({ run }: { run: Run }) {
  const tasks = run.registered_tasks ?? [];
  const artifacts =
    run.runs?.flatMap(r =>
      (r.built ?? []).filter(path => !path.startsWith('view/')).map(path => ({ path, round: r })),
    ) ?? [];
  if (!tasks.length && !artifacts.length) return null;
  return (
    <section className="space-y-2">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-500">Tasks and artifacts</h2>
      {tasks.map(t => (
        <div key={t.task_id} className="flex flex-wrap items-center gap-2">
          <Link shallow href={pageToPath('task-detail', t.task_id)} className="underline underline-offset-2">
            {t.title && t.title !== t.task_id ? t.title : humanize(t.task_id) || 'Registered Task'}
          </Link>
          {t.version != null && <span className={pill}>v{t.version}</span>}
          {t.visible_artifact_id && (
            <UniverseLink source={{ id: t.visible_artifact_id, title: 'Task files' }} />
          )}
        </div>
      ))}
      {artifacts.map(({ path, round }) => (
        <div key={round.instance_id + path}>
          <Link
            shallow
            href={
              pageToPath('task-detail', round.task_id) +
              rolloutHash({
                instanceId: encodeURIComponent(round.instance_id),
                version: round.task_version ?? null,
              })
            }
            className="break-all text-xs text-neutral-600 hover:underline"
          >
            {path}
          </Link>
        </div>
      ))}
    </section>
  );
}

export function RunDetailPage({ runRef }: { runRef: string }) {
  const { items, title, message } = useRuns(runRef);
  const run = items?.[0];
  const inputs = Object.entries(run?.inputs ?? {}).filter(
    ([key]) => !run?.source_universe || !['universe', 'universe_ref'].includes(key),
  );
  return (
    <div>
      <div className={breadcrumb + ' overflow-x-auto whitespace-nowrap'}>
        <Link shallow href="/runs" className="hover:underline">
          Runs
        </Link>{' '}
        /
        {run && (
          <>
            <h1 className="min-w-24 truncate text-sm font-medium text-neutral-900">{title(run)}</h1>
            <Status run={run} />
            {run.spend_usd != null && <span className={pill}>{spend(run)}</span>}
            <div className="ml-auto">
              <Action run={run} detail />
            </div>
          </>
        )}
      </div>
      <div className={pageBody + ' space-y-6'}>
        {message}
        {run && (
          <>
            <StageStrip stages={run.stages ?? []} />
            {(run.source_universe || inputs.length > 0) && (
              <dl className="grid grid-cols-[minmax(7rem,auto)_1fr] items-baseline gap-x-6 gap-y-2 border-y border-neutral-200 py-4 text-sm">
                {run.source_universe && (
                  <>
                    <dt className="text-neutral-500">Source Universe</dt>
                    <dd>
                      <UniverseLink source={run.source_universe} />
                    </dd>
                  </>
                )}
                {inputs.map(([key, value]) => (
                  <div key={key} className="contents">
                    <dt className="text-neutral-500">{humanize(key)}</dt>
                    <dd className="min-w-0 whitespace-pre-wrap break-words">{inputText(value)}</dd>
                  </div>
                ))}
              </dl>
            )}
            <Timeline run={run} />
            <Outputs run={run} />
            <details className="border-t border-neutral-200 pt-4 text-xs text-neutral-600">
              <summary className="cursor-pointer">Details</summary>
              <pre className="mt-2 max-h-96 overflow-auto rounded bg-neutral-50 p-3">
                {JSON.stringify(run, null, 2)}
              </pre>
            </details>
          </>
        )}
      </div>
    </div>
  );
}
