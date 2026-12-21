import { useState, type DragEvent } from 'react';
import Link from 'next/link';
import { GripVertical } from 'lucide-react';
import { Catalog, CopyChip, pill } from './shared';
import {
  ALL_UNIVERSE_QUERY_TYPES,
  normalizeUniverseType,
  universeTypeQueryValues,
  type UniverseType,
} from '../lib/universe-types';
import {
  displayUniverseName,
  firstText,
  formatUniverseDragPayload,
  isInternalUniverse,
  record,
  universePath,
} from '../lib/display-name';

export type { UniverseType };

export function UniversesPage({
  onSelectUniverse,
  selectionMode,
  selectedId,
  onSelect,
  universeType,
  embedded,
  externalSearch,
}: {
  onSelectUniverse?: (id: string, version?: number) => void;
  selectionMode?: boolean;
  selectedId?: string | null;
  onSelect?: (id: string, version?: number, type?: UniverseType) => void;
  universeType?: UniverseType;
  embedded?: boolean;
  externalSearch?: string;
}) {
  const [filter, setFilter] = useState<UniverseType | 'all'>('all');
  const selected = universeType ?? filter;
  const types =
    selected === 'all'
      ? [...ALL_UNIVERSE_QUERY_TYPES, ...(selectionMode ? [] : ['view'])]
      : universeTypeQueryValues(selected);
  const params = new URLSearchParams(types.map(t => ['type', t]));
  return (
    <Catalog
      key={selected}
      title="Universes"
      endpoint={`artifacts?${params}`}
      nameOf={displayUniverseName}
      isInternal={isInternalUniverse}
      embedded={embedded}
      externalSearch={externalSearch}
      filters={
        !universeType && (
          <select
            aria-label="Universe type"
            className="rounded border border-neutral-200 bg-white px-2 py-1"
            value={filter}
            onChange={e => setFilter(e.target.value as typeof filter)}
          >
            <option value="all">All types</option>
            <option value="service_universe">Services</option>
            <option value="file_artifact_universe">Files</option>
            <option value="coding_task_harbor">Coding</option>
          </select>
        )
      }
    >
      {item => {
        const id = String(item.id),
          version = Number(item.version);
        const type = normalizeUniverseType(item.type);
        return (
          <UniverseCard
            key={id}
            item={item}
            universeType={type}
            selected={selectionMode ? selectedId === id : undefined}
            onClick={() => (selectionMode ? onSelect?.(id, version, type) : onSelectUniverse?.(id, version))}
          />
        );
      }}
    </Catalog>
  );
}

function drag(event: DragEvent, item: Record<string, unknown>) {
  const { text, html, uri } = formatUniverseDragPayload(item, window.location.origin);
  const transfer = event.dataTransfer;
  transfer.effectAllowed = 'copy';
  transfer.setData('text/plain', text);
  transfer.setData('text/html', html);
  transfer.setData('text/uri-list', uri);
  const badge = document.createElement('div');
  badge.textContent = `${displayUniverseName(item)} · v${item.version}`;
  badge.className =
    'fixed -left-[10000px] top-0 max-w-sm truncate rounded-full border border-neutral-200 bg-white px-3 py-1.5 text-sm font-medium text-neutral-900 shadow-sm';
  document.body.appendChild(badge);
  transfer.setDragImage(badge, 12, 14);
  requestAnimationFrame(() => badge.remove());
}

export function UniverseCard({
  item,
  onClick,
  selected,
  universeType = normalizeUniverseType(item.type),
}: {
  item: Record<string, unknown>;
  onClick: () => void;
  selected?: boolean;
  universeType?: UniverseType;
}) {
  const metadata = record(item.metadata);
  const id = String(item.id);
  const title = displayUniverseName(item);
  const files = Object.keys(record(item.file_artifact_refs ?? item.file_artifact_ids)).filter(
    path => !path.startsWith('view/'),
  );
  const services = item.service_artifact_refs ?? item.service_artifact_ids;
  const count = Array.isArray(services) ? services.length : 0;
  const summary =
    item.type === 'view'
      ? 'View'
      : universeType === 'file_artifact_universe'
        ? `${files.length} file${files.length === 1 ? '' : 's'}`
        : universeType === 'coding_task_harbor'
          ? 'Coding'
          : `${count} service${count === 1 ? '' : 's'}`;
  const description = firstText(
    metadata.description,
    item.description,
    record(metadata.lineage).seed_ref,
    record(item.mirror_metadata).repo,
    files[0],
  );
  const linkClass =
    'min-w-0 truncate text-left text-sm font-medium after:absolute after:inset-0 hover:underline';
  return (
    <article
      draggable="true"
      onDragStart={e => drag(e, item)}
      title="Drag into chat or click Copy ref"
      className={`relative flex min-w-0 cursor-grab flex-col gap-2 rounded-lg border p-4 hover:bg-neutral-50 ${selected ? 'border-neutral-800 bg-neutral-50' : 'border-neutral-200'}`}
    >
      <div className="flex items-center gap-2">
        <GripVertical size={15} className="relative z-10 -ml-1 shrink-0 text-neutral-400" />
        {selected === undefined ? (
          <Link
            shallow
            draggable={false}
            href={universePath(id, Number(item.version))}
            className={linkClass}
            onClick={e => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
              e.preventDefault();
              onClick();
            }}
          >
            {title}
          </Link>
        ) : (
          <button type="button" className={linkClass} aria-pressed={selected} onClick={onClick}>
            {title}
          </button>
        )}
        <span className={pill}>v{String(item.version)}</span>
      </div>
      <div className="truncate text-xs text-neutral-600">
        {summary}
        {description && ` · ${description}`}
      </div>
      <div className="relative mt-auto flex items-center justify-between gap-2">
        <CopyChip id={id} />
        <CopyChip id={id} item={item} />
      </div>
    </article>
  );
}
