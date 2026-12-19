/**
 * The view host's primitives, drawn with the explorer's own components. A tree reaching here has passed
 * `validateTree`, so every property is from the closed list and every ref is in scope. Every string is drawn as a
 * React text node; nothing from a tree becomes markup, a URL, a style or a class. The only frame is the `html`
 * primitive's, a literal frame with an empty sandbox, which loads a file in scope from the object route.
 */
import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import { objectContentUrl } from '../shared';
import { DiffView } from '../file-comparison';
import { FilePreviewPane } from '../file-preview-pane';
import { UniverseFilesView } from '../universe-files-view';
import { diffLines } from '../../lib/text-diff';
import { readObjectText } from '../../lib/text-preview';
import type { UniverseFile } from '../../lib/universe-files';
import type { TableInput } from '../../lib/view-inputs';
import { markdownBlocks, type Inline } from '../../lib/view-markdown';
import { isPlotData, type Cell, type ValidNode } from '../../lib/view-schema';

const EDITOR_CHARS = 1024 * 1024;
const TABLE_ROWS = 200;

export type HostApi = {
  mode: 'review' | 'object';
  inputs: Record<string, unknown>;
  scope: ReadonlyMap<string, UniverseFile>;
  scopeFiles: UniverseFile[];
  previous: UniverseFile[];
  /** The earlier round's reviewer's edits of files in scope. */
  edited: UniverseFile[];
  values: Record<string, unknown>;
  setValue: (name: string, value: unknown, on?: string) => void;
  edits: Record<string, string>;
  setEdit: (ref: string, text: string) => void;
  emit: (name: string, payload: unknown) => void;
  submit: (verdict: string, event: MouseEvent) => void;
  open: (ref: string, event: MouseEvent) => void;
  /** Why a submit button can't record now, or null when it can. */
  submitHeld: string | null;
};

const str = (n: ValidNode, k: string) =>
  typeof n.props[k] === 'string' ? (n.props[k] as string) : undefined;
const num = (n: ValidNode, k: string) =>
  typeof n.props[k] === 'number' ? (n.props[k] as number) : undefined;

const TONE: Record<string, string> = {
  info: 'border-sky-300 bg-sky-50',
  good: 'border-emerald-300 bg-emerald-50',
  warn: 'border-amber-300 bg-amber-50',
  bad: 'border-rose-300 bg-rose-50',
};
const STATUS_TONE: Record<string, string> = {
  info: `${TONE.info} text-sky-900`,
  good: `${TONE.good} text-emerald-900`,
  warn: `${TONE.warn} text-amber-900`,
  bad: `${TONE.bad} text-rose-900`,
  muted: 'border-slate-300 bg-slate-50 text-slate-700',
};
const BUTTON_TONE: Record<string, string> = {
  info: 'border-sky-400 text-sky-800',
  good: 'border-emerald-500 text-emerald-800',
  warn: 'border-amber-500 text-amber-800',
  bad: 'border-rose-500 text-rose-800',
};
const GAP = ['gap-0', 'gap-1', 'gap-2', 'gap-4'];
const ALIGN: Record<string, string> = { start: 'items-start', center: 'items-center', end: 'items-end' };
const TEXT_TONE: Record<string, string> = {
  muted: 'text-[var(--muted-foreground)]',
  small: 'text-xs',
  large: 'text-2xl font-semibold',
  strong: 'font-semibold',
};
const FIELD =
  'w-full rounded border border-[var(--border)] bg-[var(--background)] px-2 py-1 text-sm';

function Children({ node, host }: { node: ValidNode; host: HostApi }) {
  return (
    <>
      {node.children.map((child, i) => (
        <ViewNode key={child.key ?? `${child.type}:${i}`} node={child} host={host} />
      ))}
    </>
  );
}

function Inlines({ runs }: { runs: Inline[] }) {
  return (
    <>
      {runs.map((run, i) =>
        run.style === 'strong' ? (
          <strong key={i}>{run.text}</strong>
        ) : run.style === 'em' ? (
          <em key={i}>{run.text}</em>
        ) : run.style === 'code' ? (
          <code key={i} className="px-1 rounded bg-[var(--secondary)] font-mono text-[0.9em]">
            {run.text}
          </code>
        ) : run.style === 'muted' ? (
          <span key={i} className="text-[var(--muted-foreground)]">
            {run.text}
          </span>
        ) : (
          <span key={i}>{run.text}</span>
        ),
      )}
    </>
  );
}

function Markdown({ source }: { source: string }) {
  const blocks = useMemo(() => markdownBlocks(source), [source]);
  const headingClass = ['', 'text-xl font-semibold', 'text-lg font-semibold', 'text-base font-semibold', 'text-sm font-semibold'];
  return (
    <div className="flex flex-col gap-2 text-sm leading-relaxed" data-primitive="markdown">
      {blocks.map((b, i) => {
        if (b.kind === 'heading')
          return (
            <div key={i} role="heading" aria-level={b.level + 1} className={headingClass[b.level]}>
              <Inlines runs={b.inlines} />
            </div>
          );
        if (b.kind === 'list') {
          const items = b.items.map((item, j) => (
            <li key={j}>
              <Inlines runs={item} />
            </li>
          ));
          return b.ordered ? (
            <ol key={i} className="list-decimal pl-5">
              {items}
            </ol>
          ) : (
            <ul key={i} className="list-disc pl-5">
              {items}
            </ul>
          );
        }
        if (b.kind === 'quote')
          return (
            <blockquote key={i} className="border-l-2 border-[var(--border)] pl-3 text-[var(--muted-foreground)]">
              <Inlines runs={b.inlines} />
            </blockquote>
          );
        if (b.kind === 'code')
          return (
            <pre key={i} className="p-2 rounded bg-[var(--secondary)] text-xs font-mono whitespace-pre overflow-auto">
              {b.text}
            </pre>
          );
        return (
          <p key={i}>
            <Inlines runs={b.inlines} />
          </p>
        );
      })}
    </div>
  );
}

function Tabs({ node, host }: { node: ValidNode; host: HostApi }) {
  const labels = (node.props.labels as string[] | undefined) ?? node.children.map((_, i) => `Tab ${i + 1}`);
  const [active, setActive] = useState(0);
  const shown = node.children[Math.min(active, Math.max(0, node.children.length - 1))];
  return (
    <div className="flex flex-col gap-2" data-primitive="tabs">
      <div className="flex gap-1 border-b border-[var(--border)]" role="tablist">
        {labels.map((label, i) => (
          <button
            key={i}
            type="button"
            role="tab"
            aria-selected={i === active}
            onClick={() => setActive(i)}
            className={`px-3 py-1.5 text-sm -mb-px border-b-2 transition-colors ${
              i === active
                ? 'border-[var(--foreground)] text-[var(--foreground)] font-medium'
                : 'border-transparent text-[var(--muted-foreground)] hover:text-[var(--foreground)]'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      {shown && <ViewNode key={`${active}:${shown.key ?? shown.type}`} node={shown} host={host} />}
    </div>
  );
}

function CellView({ cell, host }: { cell: Cell; host: HostApi }) {
  return typeof cell === 'string' ? <>{cell}</> : <ViewNode node={cell} host={host} />;
}

function Table({ node, host }: { node: ValidNode; host: HostApi }) {
  const input = str(node, 'input');
  const bound = input ? (host.inputs[input] as TableInput | null | undefined) : undefined;
  const columns = (node.props.columns as string[] | undefined) ?? bound?.columns ?? [];
  const limit = Math.max(1, Math.min(num(node, 'limit') ?? TABLE_ROWS, 5000));
  const rows: Cell[][] = (node.rows ?? bound?.rows ?? []).slice(0, limit);
  const total = node.rows ? node.rows.length : (bound?.total ?? rows.length);
  const on = str(node, 'on');
  const selected = str(node, 'selected');
  const keyOf = (row: Cell[]) => (typeof row[0] === 'string' ? row[0] : '');
  return (
    <div className="flex flex-col gap-1 min-w-0" data-primitive="table">
      <div className="rounded-lg border border-[var(--border)] overflow-auto max-h-[500px]">
        <table className="min-w-full text-xs">
          <thead className="sticky top-0 bg-[var(--secondary)]">
            <tr>
              {columns.map((c, i) => (
                <th key={i} className="px-3 py-1.5 text-left font-semibold text-[var(--muted-foreground)] whitespace-nowrap">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr
                key={r}
                data-selected={selected !== undefined && keyOf(row) === selected ? '' : undefined}
                onClick={on ? () => host.emit(on, { index: r, key: keyOf(row) }) : undefined}
                className={`border-t border-[var(--border)] ${on ? 'cursor-pointer hover:bg-[var(--accent)]' : ''} ${
                  selected !== undefined && keyOf(row) === selected ? 'bg-sky-50' : ''
                }`}
              >
                {row.map((cell, c) => (
                  <td key={c} className="px-3 py-1 align-top whitespace-pre-wrap">
                    <CellView cell={cell} host={host} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {total > rows.length && (
        <p className="text-xs text-[var(--muted-foreground)]">
          First {rows.length} of {total} rows
        </p>
      )}
    </div>
  );
}

function Meter({ node }: { node: ValidNode }) {
  const value = num(node, 'value') ?? 0;
  const max = num(node, 'max') ?? 1;
  const share = Math.max(0, Math.min(100, (100 * value) / (max || 1)));
  return (
    <div className="flex flex-col gap-1" data-primitive="meter">
      {str(node, 'label') && <span className="text-xs text-[var(--muted-foreground)]">{str(node, 'label')}</span>}
      <div className="h-2 rounded bg-[var(--secondary)] overflow-hidden" role="meter" aria-valuenow={value} aria-valuemax={max}>
        <div className="h-full bg-sky-600" style={{ width: `${share}%` }} />
      </div>
      <span className="text-xs text-[var(--muted-foreground)]">
        {value} of {max}
      </span>
    </div>
  );
}

function Slider({ node, host }: { node: ValidNode; host: HostApi }) {
  const name = str(node, 'name');
  const label = str(node, 'label') ?? name ?? 'Value';
  const min = num(node, 'min') ?? 0;
  const max = Math.max(min, num(node, 'max') ?? 100);
  const step = num(node, 'step') ?? 1;
  const current = name ? host.values[name] : undefined;
  const value = typeof current === 'number' && Number.isFinite(current)
    ? Math.max(min, Math.min(max, current)) : min;
  const { setValue } = host;
  useEffect(() => {
    if (name && current === undefined) setValue(name, min);
  }, [name, current, min, setValue]);
  return (
    <label className="flex flex-col gap-1 text-sm" data-primitive="slider">
      <span className="flex justify-between gap-2">
        {label}
        <output className="font-mono tabular-nums">{value}</output>
      </span>
      <input
        type="range" aria-label={label} name={name} disabled={!name}
        min={min} max={max} step={step > 0 ? step : 1} value={value}
        onChange={event => name && setValue(name, event.currentTarget.valueAsNumber, str(node, 'on'))}
      />
    </label>
  );
}

function axis(values: number[], size: number) {
  const low = Math.min(...values);
  const high = Math.max(...values);
  // Halve first when the span of two finite endpoints would overflow.
  const divisor = Number.isFinite(high - low) ? 1 : 2;
  const span = high / divisor - low / divisor;
  return (v: number) => span === 0 ? size / 2 : 18 + ((v / divisor - low / divisor) / span) * (size - 36);
}

function plotMarks(data: unknown, map: boolean, selected?: number) {
  if (!isPlotData(map ? 'points' : 'nums', data)) return null;
  const points = data.map((point, i) => {
    if (typeof point === 'number') return { x: i, y: point, label: String(point) };
    if (Array.isArray(point)) return { x: point[0], y: point[1], label: point.join(', ') };
    return { ...point, label: point.label ?? `${point.x}, ${point.y}` };
  });
  const x = axis(points.map(p => p.x), 320);
  const y = axis(points.map(p => p.y), 180);
  const pixels = points.map(p => ({ x: x(p.x), y: 180 - y(p.y), label: p.label }));
  return (
    <>
      {[20, 55, 90, 125, 160].map(row => (
        <line key={row} x1={0} x2={320} y1={row} y2={row} stroke="currentColor" opacity={0.15} />
      ))}
      {!map && pixels.length > 0 && (
        <polyline points={pixels.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="currentColor" strokeWidth={2} />
      )}
      {pixels.map((p, i) => (
        <circle key={i} cx={p.x} cy={p.y} r={i === selected ? 6 : 3} data-selected={i === selected ? '' : undefined}
          className={i === selected ? 'fill-amber-500' : 'fill-sky-700'}>
          <title>{p.label}</title>
        </circle>
      ))}
    </>
  );
}

const PLOT_BUTTON = 'rounded border px-2 py-1 text-xs hover:bg-[var(--accent)]';
const EMPTY_PLOT: never[] = [];
const INITIAL_CAMERA = { x: 160, y: 90, zoom: 1 };

function Plot({ node, host }: { node: ValidNode; host: HostApi }) {
  const map = node.type === 'map_plot';
  const title = str(node, 'title') || (map ? 'Positions' : 'Trend');
  const input = str(node, 'input');
  const data = node.props[map ? 'points' : 'values'] ?? (input ? host.inputs[input] : EMPTY_PLOT);
  const index = num(node, 'index');
  const marks = useMemo(() => plotMarks(data, map, index), [data, map, index]);
  const [camera, setCamera] = useState(INITIAL_CAMERA);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const width = 320 / camera.zoom;
  const height = 180 / camera.zoom;
  const zoom = (factor: number) => setCamera(c => ({ ...c, zoom: Math.min(12, Math.max(0.5, c.zoom * factor)) }));
  if (!marks) return <p role="alert">Invalid data for {title}.</p>;
  return (
    <figure data-primitive={node.type} className="min-w-0 w-full max-w-xl">
      <figcaption className="text-sm font-medium">{title}</figcaption>
      <svg
        viewBox={map ? `${camera.x - width / 2} ${camera.y - height / 2} ${width} ${height}` : '0 0 320 180'}
        role="img" aria-label={title}
        className={`w-full text-sky-700 ${map ? 'touch-none cursor-grab active:cursor-grabbing' : ''}`}
        onPointerDown={event => {
          if (!map || !event.isPrimary || event.button !== 0) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
        }}
        onPointerMove={event => {
          const start = drag.current;
          if (!start || event.pointerId !== start.id) return;
          const units = width / event.currentTarget.getBoundingClientRect().width;
          const dx = (event.clientX - start.x) * units;
          const dy = (event.clientY - start.y) * units;
          drag.current = { id: start.id, x: event.clientX, y: event.clientY };
          setCamera(c => ({ ...c, x: c.x - dx, y: c.y - dy }));
        }}
        onLostPointerCapture={() => { drag.current = null; }}
      >
        {marks}
      </svg>
      {map && (
        <div className="flex gap-2">
          <button type="button" className={PLOT_BUTTON} onClick={() => zoom(1.25)}>Zoom in</button>
          <button type="button" className={PLOT_BUTTON} onClick={() => zoom(0.8)}>Zoom out</button>
          <button type="button" className={PLOT_BUTTON} onClick={() => setCamera(INITIAL_CAMERA)}>Reset</button>
        </div>
      )}
    </figure>
  );
}

function Field({ node, host }: { node: ValidNode; host: HostApi }) {
  const name = str(node, 'name')!;
  const kind = str(node, 'kind') ?? 'text';
  const on = str(node, 'on');
  const value = host.values[name];
  const label = str(node, 'label') ?? name;
  if (kind === 'boolean') {
    return (
      <label className="inline-flex items-center gap-2 text-sm" data-primitive="input">
        <input
          type="checkbox"
          name={name}
          checked={value === true}
          onChange={e => host.setValue(name, e.target.checked, on)}
        />
        <span>{label}</span>
      </label>
    );
  }
  return (
    <label className="flex flex-col gap-1 text-sm" data-primitive="input">
      <span className="text-xs text-[var(--muted-foreground)]">{label}</span>
      {kind === 'multiline' ? (
        <textarea
          name={name}
          rows={4}
          placeholder={str(node, 'placeholder')}
          value={typeof value === 'string' ? value : value == null ? '' : String(value)}
          onChange={e => host.setValue(name, e.target.value, on)}
          className={FIELD}
        />
      ) : (
        <input
          type={kind === 'number' ? 'number' : 'text'}
          name={name}
          placeholder={str(node, 'placeholder')}
          value={value == null ? '' : String(value)}
          onChange={e =>
            host.setValue(name, kind === 'number' ? (e.target.value === '' ? null : Number(e.target.value)) : e.target.value, on)
          }
          className={FIELD}
        />
      )}
    </label>
  );
}

function Choice({ node, host }: { node: ValidNode; host: HostApi }) {
  const name = str(node, 'name')!;
  const multiple = node.props.multiple === true;
  const on = str(node, 'on');
  const options = (node.props.options as string[] | undefined) ?? [];
  const current = host.values[name];
  const chosen = multiple ? (Array.isArray(current) ? (current as unknown[]).map(String) : []) : current;
  return (
    <fieldset className="flex flex-col gap-1 text-sm" data-primitive="choice">
      <legend className="text-xs text-[var(--muted-foreground)] mb-1">{str(node, 'label') ?? name}</legend>
      <div className="flex flex-wrap gap-3">
        {options.map(option => (
          <label key={option} className="inline-flex items-center gap-1.5">
            <input
              type={multiple ? 'checkbox' : 'radio'}
              name={name}
              value={option}
              checked={multiple ? (chosen as string[]).includes(option) : chosen === option}
              onChange={e => {
                if (!multiple) return host.setValue(name, option, on);
                const set = new Set(chosen as string[]);
                if (e.target.checked) set.add(option);
                else set.delete(option);
                host.setValue(name, options.filter(o => set.has(o)), on);
              }}
            />
            <span>{option}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Editor({ node, host }: { node: ValidNode; host: HostApi }) {
  const ref = str(node, 'ref')!;
  const file = host.scope.get(ref);
  const edited = host.edits[ref];
  const [original, setOriginal] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (!file?.objectUrl) return;
    let cancelled = false;
    readObjectText(objectContentUrl(file.objectUrl), EDITOR_CHARS)
      .then(read => {
        if (cancelled) return;
        if (read.cutChars > 0) setProblem('This file is too large to edit here.');
        setOriginal(read.text);
      })
      .catch(e => !cancelled && setProblem(e instanceof Error ? e.message : 'could not read the file'));
    return () => {
      cancelled = true;
    };
  }, [file?.objectUrl]);
  return (
    <label className="flex flex-col gap-1 text-sm" data-primitive="editor">
      <span className="text-xs text-[var(--muted-foreground)]">
        {str(node, 'label') ?? `Edit ${ref}`}
        {edited !== undefined && edited !== original ? ' (edited)' : ''}
      </span>
      <textarea
        name={str(node, 'name')}
        rows={10}
        readOnly={original === null || problem !== null}
        value={edited ?? original ?? ''}
        placeholder={original === null ? 'Loading…' : undefined}
        onChange={e => host.setEdit(ref, e.target.value)}
        className={`${FIELD} font-mono text-xs`}
      />
      {problem && <span className="text-xs text-amber-700">{problem}</span>}
    </label>
  );
}

function Button({ node, host }: { node: ValidNode; host: HostApi }) {
  const label = str(node, 'label') ?? '';
  const verdict = str(node, 'submit');
  const open = str(node, 'open');
  const on = str(node, 'on');
  const tone = BUTTON_TONE[str(node, 'tone') ?? ''] ?? 'border-[var(--border)]';
  const held = verdict !== undefined ? host.submitHeld : null;
  return (
    <button
      type="button"
      disabled={held !== null}
      title={held ?? undefined}
      data-submit={verdict}
      onClick={event => {
        if (verdict !== undefined) host.submit(verdict, event);
        else if (open !== undefined) host.open(open, event);
        else if (on !== undefined) host.emit(on, node.props.payload ?? null);
      }}
      className={`inline-flex items-center gap-2 px-3 py-1.5 rounded border text-sm transition-colors hover:bg-[var(--accent)] disabled:opacity-50 disabled:cursor-not-allowed ${tone}`}
    >
      <span>{label}</span>
      {verdict !== undefined && (
        <span className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)]">
          records {verdict}
        </span>
      )}
    </button>
  );
}

export function ViewNode({ node, host }: { node: ValidNode; host: HostApi }): ReactNode {
  switch (node.type) {
    case 'stack':
      return (
        <div
          data-primitive="stack"
          className={`flex ${str(node, 'direction') === 'row' ? 'flex-row flex-wrap' : 'flex-col'} ${
            GAP[num(node, 'gap') ?? 2] ?? 'gap-2'
          } ${ALIGN[str(node, 'align') ?? ''] ?? ''}`}
        >
          <Children node={node} host={host} />
        </div>
      );
    case 'box':
      return (
        <section
          data-primitive="box"
          className={`flex flex-col gap-2 rounded-lg border p-3 min-w-0 ${TONE[str(node, 'tone') ?? ''] ?? 'border-[var(--border)]'}`}
        >
          {str(node, 'title') && <h4 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">{str(node, 'title')}</h4>}
          <Children node={node} host={host} />
        </section>
      );
    case 'tabs':
      return <Tabs node={node} host={host} />;
    case 'text':
      return (
        <span
          data-primitive="text"
          className={`${TEXT_TONE[str(node, 'tone') ?? ''] ?? ''} ${node.props.mono === true ? 'font-mono' : ''} ${
            str(node, 'tone') === 'large' ? 'block' : ''
          } whitespace-pre-wrap`}
        >
          {str(node, 'value') ?? ''}
        </span>
      );
    case 'markdown': {
      const input = str(node, 'input');
      const bound = input ? host.inputs[input] : undefined;
      const source = input
        ? typeof bound === 'string'
          ? bound
          : bound == null
            ? ''
            : JSON.stringify(bound, null, 2)
        : (str(node, 'value') ?? '');
      return <Markdown source={source} />;
    }
    case 'table':
      return <Table node={node} host={host} />;
    case 'meter':
      return <Meter node={node} />;
    case 'badge':
      return (
        <span data-primitive="badge" className={`inline-flex self-start rounded-full border px-2 py-0.5 text-xs font-medium ${STATUS_TONE[str(node, 'tone') ?? 'muted']}`}>
          {str(node, 'value')}
        </span>
      );
    case 'metric':
      return (
        <div data-primitive="metric" className={`flex flex-col rounded-lg border p-3 ${STATUS_TONE[str(node, 'tone') ?? 'muted']}`}>
          <span className="text-xs">{str(node, 'label')}</span>
          <strong className="text-2xl tabular-nums">{str(node, 'value')}</strong>
        </div>
      );
    case 'chart':
    case 'map_plot':
      return <Plot node={node} host={host} />;
    case 'slider':
      return <Slider node={node} host={host} />;
    case 'file': {
      const file = host.scope.get(str(node, 'ref')!)!;
      return <FilePreviewPane key={file.path} file={file} files={host.scopeFiles} />;
    }
    case 'files': {
      const refs = node.props.refs as string[] | undefined;
      const files = refs ? host.scopeFiles.filter(f => refs.includes(f.path)) : host.scopeFiles;
      return (
        <UniverseFilesView
          files={files}
          previous={str(node, 'compare') === 'previous' ? host.previous : undefined}
          edited={str(node, 'compare') === 'previous' ? host.edited : undefined}
        />
      );
    }
    case 'diff':
      return <DiffView diff={diffLines(str(node, 'before') ?? '', str(node, 'after') ?? '')} label={str(node, 'label')} />;
    case 'html': {
      const file = host.scope.get(str(node, 'ref')!)!;
      return file.objectUrl ? (
        <iframe
          src={objectContentUrl(file.objectUrl)}
          title={str(node, 'title') ?? file.path}
          sandbox=""
          className="w-full h-[480px] rounded border border-[var(--border)] bg-white"
        />
      ) : (
        <p className="text-xs text-[var(--muted-foreground)]">{file.path} is not stored.</p>
      );
    }
    case 'input':
      return <Field node={node} host={host} />;
    case 'choice':
      return <Choice node={node} host={host} />;
    case 'editor':
      return <Editor node={node} host={host} />;
    case 'button':
      return <Button node={node} host={host} />;
  }
}
