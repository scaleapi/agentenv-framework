import { Check, Copy, Search, RefreshCw } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { formatUniverseDragPayload, record, humanize, universePath } from '../lib/display-name';
import Link from 'next/link';

/** Base URL for hub API calls. Empty by default → same-origin relative paths that next.config.mjs rewrites to
 * the hub. The `?? ''` is load-bearing: ~144 call sites interpolate it unguarded, so `undefined` would produce
 * `/undefined/api/v1/...` — and the catch-all answers 200 text/html, so it fails quietly. */
export const BACKEND_URL = process.env.NEXT_PUBLIC_AGENT_ENV_HUB_BACKEND_URL ?? '';

export const FRAMEWORK_DOCS_URL = 'https://www.agentenvframework.com/docs';

export function apiFetch(input: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers);
  headers.set('x-agent-env-client', 'agent-env-explorer');
  return fetch(input, { ...init, headers });
}

// Same-origin URL proxying an object-store blob through the /objects/content seam — works for any store and, being same-origin, dodges the store's CORS.
export function objectContentUrl(objectUrl: string): string {
  return `${BACKEND_URL}/api/v1/objects/content?object_url=${encodeURIComponent(objectUrl)}`;
}

export function objectPreviewUrl(objectUrl: string): string {
  return `${BACKEND_URL}/api/v1/objects/preview?object_url=${encodeURIComponent(objectUrl)}`;
}

export function objectDownloadUrl(objectUrl: string): string {
  return `${BACKEND_URL}/api/v1/objects/download?object_url=${encodeURIComponent(objectUrl)}`;
}

export function universeThumbnailUrl(id: string, version?: number | null): string {
  const base = `${BACKEND_URL}/api/v1/artifacts/${encodeURIComponent(id)}`;
  return version != null ? `${base}/versions/${version}/thumbnail` : `${base}/thumbnail`;
}

export const SECTION_HEADER_CLASS =
  'text-sm font-semibold uppercase tracking-wider text-[var(--muted-foreground)]';

export function formatCellValue(col: string, value: unknown): string {
  if (col === 'created_at_utc' && typeof value === 'string') {
    return new Date(value).toLocaleString('en-US', {
      timeZone: 'America/Los_Angeles',
      timeZoneName: 'short',
    });
  }
  return String(value ?? '');
}

export interface PaginatedResponse {
  items: Record<string, unknown>[];
  total: number;
  limit: number;
  offset: number;
}

export type Page =
  | 'explore'
  | 'workflows'
  | 'runs'
  | 'run-detail'
  | 'environments'
  | 'env-detail'
  | 'universes'
  | 'universe-detail'
  | 'tasks'
  | 'task-detail'
  | 'agents'
  | 'agent-detail'
  | 'task-runner'
  | 'reviews'
  | 'review'
  | 'docs';

export const PAGE_PATH: Partial<Record<Page, string>> = {
  explore: '/',
  workflows: '/workflows',
  runs: '/runs',
  'run-detail': '/runs',
  environments: '/environments',
  'env-detail': '/environments',
  universes: '/universes',
  'universe-detail': '/universes',
  tasks: '/tasks',
  'task-detail': '/tasks',
  agents: '/agents',
  'agent-detail': '/agents',
  'task-runner': '/task-runner',
  reviews: '/reviews',
  review: '/reviews',
  docs: '/docs',
};

export function pageToPath(page: Page, entityId?: string | null): string {
  const base = PAGE_PATH[page] ?? '/';
  // A review is named by two segments, each already percent-encoded: /reviews/{instance_id}/{step_id}.
  if (page === 'review' && entityId) return `${base}/${entityId}`;
  return entityId ? `${base}/${encodeURIComponent(entityId)}` : base;
}

/** A real anchor for in-place SPA navigation. Rendering as <button> loses link affordances (hover URL,
 * cmd/middle-click new tab, right-click open). Emit an href and bail on modified clicks; keep shallow nav for plain clicks. */
export function EntityLink({
  page,
  entityId,
  onNavigate,
  className,
  title,
  children,
}: {
  page: Page;
  entityId: string;
  onNavigate: () => void;
  className?: string;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <Link
      href={pageToPath(page, entityId)}
      className={className}
      title={title}
      onClick={e => {
        // Modified clicks belong to the browser (new tab / new window).
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        onNavigate();
      }}
    >
      {children}
    </Link>
  );
}

export const MODEL_OPTIONS = [
  'claude-sonnet-4-6',
  'claude-opus-4-7',
  'claude-opus-4-6',
  'claude-opus-5',
  'claude-sonnet-5',
  'claude-sonnet-4-5',
  'claude-haiku-4-5',
  'gpt-4o',
  'gpt-4o-mini',
  'o3',
  'o3-mini',
  'o4-mini',
  'gemini/gemini-3-flash',
  'gemini/gemini-3.6-flash',
  'gemini/gemini-pro-latest',
  'gemini/gemini-2.5-pro',
  'gemini/gemini-2.5-flash',
  'gemini/gemini-2.0-flash',
  'fireworks_ai/kimi-k2p7-code',
];

export const TAG_LIMIT = 3;

export function TagList({ items, limit, suffix }: { items: string[]; limit: number; suffix: string }) {
  if (items.length === 0) return null;
  const visible = items.slice(0, limit);
  const overflow = items.length - limit;

  return (
    <>
      {visible.map(id => (
        <span
          key={id}
          title={id}
          className="inline-block max-w-full truncate align-bottom px-2 py-0.5 rounded text-[11px] font-medium bg-[var(--secondary)] text-[var(--foreground)]"
        >
          {id}
        </span>
      ))}
      {overflow > 0 && (
        <span className="inline-block px-2 py-0.5 rounded text-[11px] text-[var(--muted-foreground)]">
          +{overflow} more {suffix}
          {overflow !== 1 ? 's' : ''}
        </span>
      )}
    </>
  );
}

export function MetadataTable({ metadata }: { metadata: Record<string, unknown> }) {
  if (Object.keys(metadata).length === 0) return null;
  return (
    <div className="mb-6">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
        Metadata
      </h3>
      <div className="rounded-lg border border-[var(--border)] overflow-hidden w-fit">
        <table className="text-sm">
          <tbody>
            {Object.entries(metadata).map(([key, value]) => (
              <tr key={key} className="border-b border-[var(--border)] last:border-b-0">
                <td className="px-3 py-1.5 text-[var(--muted-foreground)] font-mono whitespace-nowrap">
                  {key}
                </td>
                <td className="px-3 py-1.5 text-[var(--foreground)] font-mono break-all">
                  {typeof value === 'object' && value !== null ? (
                    <details className="text-xs">
                      <summary className="cursor-pointer text-[var(--muted-foreground)] hover:text-[var(--foreground)] select-none">
                        {Array.isArray(value)
                          ? `Array (${value.length})`
                          : `Object (${Object.keys(value as Record<string, unknown>).length} keys)`}
                      </summary>
                      <pre className="mt-1.5 p-2 rounded-md bg-[var(--secondary)] overflow-auto max-h-80 max-w-xl whitespace-pre text-[var(--foreground)]">
                        {JSON.stringify(value, null, 2)}
                      </pre>
                    </details>
                  ) : typeof value === 'string' && /^\d{4}-\d{2}-\d{2}T/.test(value) ? (
                    new Date(value).toLocaleString('en-US', {
                      timeZone: 'America/Los_Angeles',
                      month: 'numeric',
                      day: 'numeric',
                      year: 'numeric',
                      hour: 'numeric',
                      minute: '2-digit',
                      second: '2-digit',
                      hour12: true,
                      timeZoneName: 'short',
                    })
                  ) : (
                    String(value)
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export const EXPECTED_VALIDATION_KEYS = ['mcp_tool_schema_validation', 'mcp_tool_correctness_validation'];

export type ValidationStatus = 'passed' | 'issues' | 'stale' | 'missing';

export function getValidationStatus(metadata: Record<string, unknown>): ValidationStatus {
  const presentKeys = EXPECTED_VALIDATION_KEYS.filter(k => k in metadata);
  if (presentKeys.length === 0) return 'missing';
  if (presentKeys.length < EXPECTED_VALIDATION_KEYS.length) return 'stale';
  const hasFailed = presentKeys.some(k => {
    const v = metadata[k] as Record<string, unknown> | null;
    return v && v.passed === false;
  });
  return hasFailed ? 'issues' : 'passed';
}

export const pill =
  'inline-flex shrink-0 items-center gap-1 rounded bg-neutral-100 px-2 py-0.5 text-xs text-neutral-600';
export const quietButton =
  'inline-flex shrink-0 items-center gap-1.5 rounded border border-neutral-200 px-2 py-1 text-xs text-neutral-600 hover:bg-neutral-100';
export const pageBody = 'mx-auto w-full max-w-6xl px-4 sm:px-8 py-6 text-sm';
export const breadcrumb =
  'flex h-11 shrink-0 items-center gap-2 border-b border-neutral-200 px-4 text-sm text-neutral-600';

export function CopyChip({ id, item }: { id: string; item?: Record<string, unknown> }) {
  const [feedback, setFeedback] = useState('');
  useEffect(() => {
    if (!feedback) return;
    const timer = setTimeout(() => setFeedback(''), 1800);
    return () => clearTimeout(timer);
  }, [feedback]);
  return (
    <button
      type="button"
      title={item ? 'Copy ref' : `Copy ID · ${id}`}
      className={
        item
          ? quietButton
          : 'inline-flex min-w-0 max-w-48 items-center gap-1 truncate rounded px-1 py-1 text-xs text-neutral-500 hover:bg-neutral-100'
      }
      onClick={async e => {
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(
            item ? formatUniverseDragPayload(item, window.location.origin).text : id,
          );
          setFeedback('Copied');
        } catch {
          setFeedback('Copy failed');
        }
      }}
    >
      {feedback === 'Copied' ? <Check size={12} /> : <Copy size={12} className="shrink-0" />}
      <span aria-live="polite" className="truncate">
        {feedback || (item ? 'Copy ref' : id)}
      </span>
    </button>
  );
}

export function UniverseLink({ source }: { source: { id: string; version?: number; title?: string } }) {
  return (
    <Link
      shallow
      href={universePath(source.id, source.version)}
      title={source.id}
      className="inline-flex min-w-0 max-w-full items-center gap-1 rounded bg-neutral-100 px-2 py-0.5 text-xs text-neutral-700 hover:underline"
    >
      <span className="truncate">
        {(source.title !== source.id && source.title) || humanize(source.id) || 'Universe'}
      </span>
      {source.version != null && <span>v{source.version}</span>}
    </Link>
  );
}

export function SearchBox({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (text: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const focus = (e: KeyboardEvent) => {
      if (
        e.key !== '/' ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        (e.target instanceof HTMLElement &&
          (e.target.isContentEditable || e.target.closest('input,textarea,select')))
      )
        return;
      e.preventDefault();
      input.current?.focus();
    };
    document.addEventListener('keydown', focus);
    return () => document.removeEventListener('keydown', focus);
  }, []);
  return (
    <label className="flex h-8 min-w-36 flex-1 items-center gap-2 rounded-md border border-neutral-200 bg-white px-2.5 text-neutral-500 focus-within:border-neutral-500 sm:max-w-xs">
      <Search size={14} />
      <input
        type="search"
        ref={input}
        placeholder={label}
        aria-label={label}
        value={value}
        onChange={e => onChange(e.target.value)}
        className="min-w-0 flex-1 bg-transparent text-sm text-neutral-900 outline-none"
        onKeyDown={e => {
          if (e.key === 'Escape') {
            onChange('');
            e.currentTarget.blur();
          }
        }}
      />
      <kbd className="rounded border border-neutral-200 px-1 text-xs">/</kbd>
    </label>
  );
}

type CatalogItem = Record<string, unknown>;

export function Catalog({
  title,
  endpoint,
  embedded,
  externalSearch,
  isInternal,
  nameOf,
  filters,
  children,
}: {
  title: string;
  endpoint: string;
  embedded?: boolean;
  externalSearch?: string;
  isInternal: (item: CatalogItem) => boolean;
  nameOf: (item: CatalogItem) => string;
  filters?: React.ReactNode;
  children: (item: CatalogItem) => React.ReactNode;
}) {
  const [search, setSearch] = useState('');
  const [internal, setInternal] = useState(false);
  const [items, setItems] = useState<CatalogItem[]>([]);
  const [reload, setReload] = useState(0);
  const [offset, setOffset] = useState(0);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const query = (externalSearch ?? search).trim().toLowerCase();
  const visible = items.filter(item => {
    if (!internal && isInternal(item)) return false;
    return (
      !query ||
      [item.id, nameOf(item), item.description, record(item.metadata).description].some(v =>
        String(v ?? '')
          .toLowerCase()
          .includes(query),
      )
    );
  });
  if (query)
    visible.sort(
      (a, b) => Number(String(b.id).toLowerCase() === query) - Number(String(a.id).toLowerCase() === query),
    );

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({ limit: '100', offset: String(offset) });
    setLoading(true);
    setError('');
    apiFetch(`${BACKEND_URL}/api/v1/${endpoint}${endpoint.includes('?') ? '&' : '?'}${params}`, {
      signal: controller.signal,
    })
      .then(res => {
        if (!res.ok) throw new Error(`Could not load ${title} (${res.status})`);
        return res.json();
      })
      .then((data: PaginatedResponse) => {
        if (controller.signal.aborted) return;
        setItems(prev => (offset ? [...prev, ...data.items] : data.items));
        setMore(data.items.length > 0 && offset + data.items.length < data.total);
      })
      .catch(e => {
        if (!controller.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [endpoint, offset, reload, title]);

  useEffect(() => {
    if (loading || error || !more || visible.length >= 12) return;
    const timer = setTimeout(() => setOffset(items.length), 250);
    return () => clearTimeout(timer);
  }, [loading, error, more, items.length, visible.length]);

  return (
    <section className={embedded ? '' : pageBody}>
      {!embedded && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h1 className="text-lg font-semibold">{title}</h1>
          <SearchBox label={`Search ${title.toLowerCase()}`} value={search} onChange={setSearch} />
        </div>
      )}
      <div className="mb-3 flex flex-wrap items-center gap-3 text-xs text-neutral-600">
        {filters}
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
          disabled={loading}
          onClick={() => {
            setOffset(0);
            setReload(n => n + 1);
          }}
          className="rounded p-1 hover:bg-neutral-100"
        >
          <RefreshCw size={13} className={loading ? 'animate-spin' : ''} />
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {visible.length > 0 && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">{visible.map(children)}</div>
      )}
      {!visible.length && !error && (
        <p className="py-8 text-center text-neutral-500">
          {loading || more ? 'Loading…' : `No ${title.toLowerCase()} found`}
        </p>
      )}
      {more && visible.length > 0 && (
        <button className={quietButton + ' mt-4'} disabled={loading} onClick={() => setOffset(items.length)}>
          {loading ? 'Loading…' : 'Show more'}
        </button>
      )}
    </section>
  );
}
