import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { Popover } from '@radix-ui/themes';
import {
  BACKEND_URL,
  apiFetch,
  MetadataTable,
  breadcrumb,
  CopyChip,
  quietButton,
  formatCellValue,
} from './shared';
import { UniverseFilesView } from './universe-files-view';
import { ViewHost } from './view-host/view-host';
import { useStoredView } from './view-host/stored-view';
import { universeFiles } from '../lib/universe-files';
import { safeHref } from '../lib/safe-url';
import { displayUniverseName, firstText, record } from '../lib/display-name';

type Props = {
  universeId: string;
  initialVersion?: number;
  onVersionChange: (version: number) => void;
  onBack: () => void;
};

export function UniverseDetailPage({ universeId, initialVersion, onVersionChange, onBack }: Props) {
  const [artifact, setArtifact] = useState<Record<string, unknown> | null>(null);
  const [versions, setVersions] = useState<number[]>([]);
  const [error, setError] = useState('');
  const [filesTab, setFilesTab] = useState(false);
  const base = `${BACKEND_URL}/api/v1/artifacts/${encodeURIComponent(universeId)}`;
  useEffect(() => {
    const controller = new AbortController();
    apiFetch(base + '/versions', { signal: controller.signal })
      .then(res => (res.ok ? res.json() : []))
      .then((list: { version: number }[]) => setVersions(list.map(v => v.version)))
      .catch(() => {
        if (!controller.signal.aborted) setVersions([]);
      });
    return () => controller.abort();
  }, [base]);
  useEffect(() => {
    const controller = new AbortController();
    setArtifact(null);
    setError('');
    setFilesTab(false);
    apiFetch(base + (initialVersion != null ? `?version=${initialVersion}` : ''), {
      signal: controller.signal,
    })
      .then(res => {
        if (!res.ok) throw new Error(`Could not load Universe (${res.status})`);
        return res.json();
      })
      .then(data => {
        if (!controller.signal.aborted) {
          setArtifact(data);
          const loadedFiles = universeFiles(data);
          const hasHtml = loadedFiles.some(f => /\.html?$/i.test(f.path));
          setFilesTab(hasHtml);
        }
      })
      .catch(e => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [base, initialVersion]);

  const files = useMemo(() => (artifact ? universeFiles(artifact) : []), [artifact]);
  const scope = useMemo(() => ({ files }), [files]);
  const version = Number(artifact?.version);
  const viewRef = firstText(artifact?.view);
  const view = useStoredView(viewRef || null);
  const metadata = record(artifact?.metadata);
  const services = Array.isArray(artifact?.services) ? artifact.services.map(record) : [];
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className={breadcrumb}>
        <Link shallow href="/" className="hidden hover:underline sm:inline">
          Explore
        </Link>
        <span className="hidden sm:inline">/</span>
        <button onClick={onBack} className="hover:underline">
          Universes
        </button>
        <span>/</span>
        {artifact && (
          <>
            <h1
              className="min-w-0 truncate text-sm font-medium text-neutral-900"
              title={displayUniverseName(artifact)}
            >
              {displayUniverseName(artifact)}
            </h1>
            <select
              value={version}
              aria-label="Universe version"
              onChange={e => onVersionChange(Number(e.target.value))}
              className="rounded border border-neutral-200 bg-white px-1 py-1 text-xs"
            >
              {[...new Set([version, ...versions])]
                .sort((a, b) => b - a)
                .map(v => (
                  <option key={v} value={v}>
                    v{v}
                  </option>
                ))}
            </select>
            <div className="hidden min-w-0 md:flex">
              <CopyChip id={universeId} />
            </div>
            <div className="ml-auto flex shrink-0 items-center gap-2">
              {viewRef && (
                <div className="flex rounded-md bg-neutral-100 p-0.5 text-xs">
                  {['View', 'Files'].map(tab => (
                    <button
                      key={tab}
                      aria-pressed={filesTab === (tab === 'Files')}
                      onClick={() => setFilesTab(tab === 'Files')}
                      className="rounded px-2 py-1 aria-pressed:bg-white aria-pressed:text-neutral-900 aria-pressed:shadow-sm"
                    >
                      {tab}
                    </button>
                  ))}
                </div>
              )}
              <CopyChip id={universeId} item={artifact} />
              <Popover.Root>
                <Popover.Trigger>
                  <button className={quietButton}>Details</button>
                </Popover.Trigger>
                <Popover.Content align="end" style={{ width: 'min(90vw, 560px)', maxHeight: '75dvh' }}>
                  <div className="mb-4 flex flex-wrap items-center gap-2 text-xs text-neutral-600">
                    <CopyChip id={universeId} />
                    {String(artifact.type)}
                    {Boolean(artifact.created_at_utc) &&
                      formatCellValue('created_at_utc', artifact.created_at_utc)}
                  </div>
                  {services.length > 0 && (
                    <section className="mb-4 text-sm">
                      <h2 className="font-medium">Services</h2>
                      {services.map(s => (
                        <div key={String(s.artifact_id)}>
                          {firstText(s.service_name, s.artifact_id)} · {String(s.artifact_id)}{' '}
                          {s.version != null && `v${s.version}`}
                        </div>
                      ))}
                    </section>
                  )}
                  <MetadataTable metadata={{ ...metadata, ...record(artifact.metadata_refs) }} />
                </Popover.Content>
              </Popover.Root>
            </div>
          </>
        )}
      </div>
      {!artifact ? (
        <p className="p-4 text-sm">{error || 'Loading…'}</p>
      ) : (
        <div key={version} className="flex min-h-0 flex-1 flex-col overflow-auto">
          {viewRef && !filesTab ? (
            !view || view.state === 'loading' ? (
              <p className="p-4 text-sm">Loading view…</p>
            ) : view.state === 'error' ? (
              <p role="alert" className="p-4 text-sm">
                {view.error}. Open Files to browse this Universe.
              </p>
            ) : (
              <ViewHost
                document={view.document}
                identity={view.identity}
                mode="object"
                scope={scope}
                context={{ kind: 'universe', id: universeId, version }}
              />
            )
          ) : artifact.type === 'coding_task_harbor' ? (
            <div className="p-5">
              <CodingTaskHarborDetails artifact={artifact} />
            </div>
          ) : (
            <UniverseFilesView files={files} />
          )}
        </div>
      )}
    </div>
  );
}

function CodingTaskHarborDetails({ artifact }: { artifact: Record<string, unknown> }) {
  const bundle = (artifact.bundle ?? {}) as Record<string, string | undefined>;
  const mirror = (artifact.mirror_metadata ?? {}) as Record<string, unknown>;
  const harbor = (artifact.harbor ?? {}) as Record<string, unknown>;
  const milestones = (artifact.milestones ?? {}) as Record<string, string>;

  const owner = String(mirror.owner ?? artifact.owner ?? '');
  const repo = String(mirror.repo ?? artifact.repo ?? '');
  const baseCommit = String(mirror.base_commit ?? artifact.base_commit ?? '');
  const repoUrl = String(mirror.repo_url ?? artifact.repo_url ?? '');
  const harvestId = String(mirror.harvest_id ?? '');
  const taskName = String(harbor.name ?? '');
  const taskDescription = String(harbor.description ?? '');

  const bundlePieces = (
    [
      ['Dockerfile', 'docker_file'],
      ['Image', 'docker_image'],
      ['Interface', 'interface_md'],
      ['Run script', 'run_script'],
      ['Golden patch', 'golden_patch'],
      ['Test patch', 'test_patch'],
    ] as const
  ).filter(([, key]) => !!bundle[key]);

  return (
    <>
      {(owner || repo || baseCommit || repoUrl) && (
        <div className="mb-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
            Source
          </h3>
          <div className="flex flex-col gap-1 text-sm font-mono">
            {(owner || repo) && (
              <div>
                <span className="text-[var(--muted-foreground)]">repo: </span>
                <span className="text-[var(--foreground)]">
                  {owner && repo ? `${owner}/${repo}` : owner || repo}
                </span>
              </div>
            )}
            {baseCommit && (
              <div>
                <span className="text-[var(--muted-foreground)]">base_commit: </span>
                <span className="text-[var(--foreground)]">{baseCommit}</span>
              </div>
            )}
            {repoUrl && (
              <div>
                <span className="text-[var(--muted-foreground)]">url: </span>
                <a
                  href={safeHref(repoUrl)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[var(--foreground)] underline hover:text-violet-600"
                >
                  {repoUrl}
                </a>
              </div>
            )}
            {harvestId && (
              <div>
                <span className="text-[var(--muted-foreground)]">harvest_id: </span>
                <span className="text-[var(--foreground)]">{harvestId}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {(taskName || taskDescription) && (
        <div className="mb-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
            Task
          </h3>
          {taskName && <div className="text-sm font-mono text-[var(--foreground)]">{taskName}</div>}
          {taskDescription && (
            <p className="text-sm text-[var(--muted-foreground)] mt-1 whitespace-pre-wrap">
              {taskDescription}
            </p>
          )}
        </div>
      )}

      {bundlePieces.length > 0 && (
        <div className="mb-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
            Bundle ({bundlePieces.length})
          </h3>
          <div className="flex flex-col gap-1.5 max-w-3xl">
            {bundlePieces.map(([label, key]) => (
              <div
                key={key}
                className="flex items-center justify-between gap-3 px-3.5 py-2 rounded-lg bg-[var(--secondary)]"
              >
                <div className="flex flex-col min-w-0">
                  <span className="text-sm text-[var(--foreground)]">{label}</span>
                  <a
                    href={safeHref(bundle[key])}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-[var(--muted-foreground)] font-mono text-xs truncate hover:underline"
                  >
                    {bundle[key]}
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {Object.keys(milestones).length > 0 && (
        <div className="mb-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
            Milestones ({Object.keys(milestones).length})
          </h3>
          <div className="flex flex-col gap-1.5 max-w-3xl">
            {Object.entries(milestones).map(([k, v]) => (
              <div
                key={k}
                className="flex items-center justify-between gap-3 px-3.5 py-2 rounded-lg bg-[var(--secondary)]"
              >
                <span className="font-mono text-sm text-[var(--foreground)] truncate">{k}</span>
                <a
                  href={safeHref(v)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[var(--muted-foreground)] font-mono text-xs truncate hover:underline"
                >
                  {v}
                </a>
              </div>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
