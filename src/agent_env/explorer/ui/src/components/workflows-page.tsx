import { useEffect, useState } from 'react';
import { ArrowRight, ArrowLeftRight, Check, Clock, RefreshCw } from 'lucide-react';
import { apiFetch, BACKEND_URL, pageBody, pill, SearchBox } from './shared';
import { humanize, isInternalWorkflow } from '../lib/display-name';

type Stage = {
  slot?: string;
  id?: string;
  label?: string;
  impl?: string;
  swappable_with?: string[];
  status?: string;
};
type Workflow = {
  name: string;
  title?: string;
  plugin?: string;
  description?: string;
  takes?: { kind?: string; id?: string } | string;
  takes_kind?: string;
  builds?: string;
  inputs?: Record<string, { type: string; description?: string; required?: boolean }>;
  stages?: Stage[];
};

export function StageStrip({ stages }: { stages: Stage[] }) {
  if (!stages.length) return null;
  return (
    <div className="space-y-2">
      <ol aria-label="Stages" className="flex flex-wrap items-center gap-1 text-xs">
        {stages.map((stage, index) => {
          const name = stage.slot || stage.id || stage.label;
          const status = stage.status;
          return (
            <li key={name} className="flex items-center gap-1">
              {index > 0 && <ArrowRight className="text-neutral-400" size={13} />}
              <span
                title={[stage.label, stage.impl].filter(Boolean).join(' · ')}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 ${status === 'pending' ? 'border-dashed border-neutral-200 text-neutral-500' : status === 'waiting' || status === 'running' ? 'border-neutral-800 bg-neutral-900 text-white' : 'border-neutral-200 bg-neutral-50'}`}
              >
                {status === 'completed' && <Check size={12} />}
                {status === 'waiting' && <Clock size={12} />}
                {name}
                {status && (
                  <span className={status === 'completed' || status === 'pending' ? 'sr-only' : 'opacity-80'}>
                    {' '}
                    · {status}
                  </span>
                )}
                {!!stage.swappable_with?.length && (
                  <span className="inline-flex items-center gap-1 text-neutral-500">
                    <ArrowLeftRight size={12} />
                    swappable
                  </span>
                )}
              </span>
            </li>
          );
        })}
      </ol>
      {stages
        .filter(s => s.swappable_with?.length)
        .map(stage => (
          <div key={stage.slot} className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-medium">{stage.slot}</span>
            <code className="break-all text-neutral-600">
              {[stage.impl, ...(stage.swappable_with ?? [])].filter(Boolean).join(' ↔ ')}
            </code>
          </div>
        ))}
    </div>
  );
}

export async function workflowData<T>(suffix: string, signal: AbortSignal): Promise<T | null> {
  const response = await apiFetch(`${BACKEND_URL}/api/v1/workflows${suffix}`, { signal });
  if (response.status === 404 || response.status === 204) return null;
  if (!response.ok) throw new Error(`Workflow request failed (${response.status})`);
  if (response.headers.get('content-type')?.includes('text/html')) return null;
  return response.json();
}

export function WorkflowsPage({ embedded, externalSearch }: { embedded?: boolean; externalSearch?: string }) {
  const [search, setSearch] = useState('');
  const [internal, setInternal] = useState(false);
  const [reload, setReload] = useState(0);
  const [items, setItems] = useState<Workflow[] | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    workflowData<{ items: Workflow[] }>('', controller.signal)
      .then(data => setItems(data?.items ?? []))
      .catch(e => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [reload]);
  const query = (externalSearch ?? search).toLowerCase().trim();
  const visible = items?.filter(w => {
    if (!internal && isInternalWorkflow(w)) return false;
    return [
      w.name,
      w.title,
      humanize(w.name),
      w.plugin,
      w.description,
      w.builds,
      ...(w.stages ?? []).flatMap(s => [s.slot, s.impl, ...(s.swappable_with ?? [])]),
    ]
      .join(' ')
      .toLowerCase()
      .includes(query);
  });
  return (
    <section className={embedded ? 'space-y-4' : pageBody + ' space-y-4'}>
      {!embedded && (
        <div className="flex items-center justify-between gap-3">
          <h1 className="text-lg font-semibold">Workflows</h1>
          <SearchBox label="Search workflows" value={search} onChange={setSearch} />
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3 text-xs text-neutral-600">
        <label className="ml-auto flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            className="accent-neutral-800"
            checked={internal}
            onChange={e => setInternal(e.target.checked)}
          />
          Show internal
        </label>
        <button
          type="button"
          title="Refresh"
          aria-label="Refresh"
          disabled={!items && !error}
          onClick={() => {
            setItems(null);
            setReload(n => n + 1);
          }}
          className="rounded p-1 hover:bg-neutral-100"
        >
          <RefreshCw size={13} className={!items && !error ? 'animate-spin' : ''} />
        </button>
      </div>
      {error ? (
        <p role="alert">{error}</p>
      ) : !visible ? (
        <p>Loading…</p>
      ) : !visible.length ? (
        <p className="py-8 text-center text-neutral-500">
          {items?.length ? 'No matching workflows.' : 'No workflows available.'}
        </p>
      ) : (
        visible.map(w => {
          const takes = typeof w.takes === 'string' ? w.takes : w.takes?.kind || w.takes_kind;
          return (
            <article key={w.name} className="space-y-4 rounded-lg border border-neutral-200 p-5">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-semibold">{w.title || humanize(w.name)}</h2>
                  {w.plugin && <span className={pill}>{w.plugin}</span>}
                </div>
                {w.description && <p className="text-neutral-600">{w.description}</p>}
              </div>
              <div className="flex flex-wrap gap-2">
                {takes && <span className={pill}>Takes {humanize(takes)}</span>}
                {w.builds && <span className={pill + ' max-w-full'}>Builds {w.builds}</span>}
              </div>
              <StageStrip stages={w.stages ?? []} />
              {w.inputs && Object.keys(w.inputs).length > 0 && (
                <div className="flex flex-wrap gap-x-4 gap-y-2 border-t border-neutral-100 pt-3 text-xs">
                  <span className="text-neutral-500">Inputs</span>
                  {Object.entries(w.inputs).map(([name, input]) => (
                    <span key={name} title={input.description}>
                      {humanize(name)}{' '}
                      <span className="text-neutral-500">
                        {input.type}
                        {input.required ? ' *' : ''}
                      </span>
                    </span>
                  ))}
                </div>
              )}
            </article>
          );
        })
      )}
    </section>
  );
}
