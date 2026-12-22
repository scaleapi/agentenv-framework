import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Download, Maximize2, Minimize2, PanelLeft, RotateCw } from 'lucide-react';
import { BACKEND_URL, apiFetch, objectContentUrl, objectDownloadUrl, objectPreviewUrl } from './shared';
import { createPreviewBridgeResponder, type PreviewDraft } from '../lib/preview-bridge';
import {
  ArtifactDocxPreview,
  ArtifactImagePreview,
  ArtifactPdfPreview,
  ArtifactPptxPreview,
  ArtifactTextPreview,
  ArtifactXlsxPreview,
  LARGE_FILE_BYTES,
  formatBytes,
} from './file-previews';
import {
  previewKindFor,
  tableFormat,
  type PreviewKind,
  type TableFormat,
} from '../lib/file-kinds';
import { tablePreview, tablePreviewOfStart } from '../lib/table-preview';
import {
  RECORDING_MANIFEST,
  readRecordingManifest,
  recordingPlan,
  type ManifestRead,
  type RecordingPlan,
} from '../lib/recording';
import {
  readObjectStart,
  readObjectText,
  textForPreview,
  type ObjectText,
} from '../lib/text-preview';
import { markdownBlocks, type Inline } from '../lib/view-markdown';
import type { UniverseFile } from '../lib/universe-files';

const TABLE_ROWS = 50;
const TABLE_START_BYTES = 256 * 1024;
const RICH_KINDS: PreviewKind[] = ['html', 'markdown', 'diff'];
const TEXT_KINDS: PreviewKind[] = ['text', 'json', 'table', ...RICH_KINDS];
const MEDIA_KINDS: PreviewKind[] = ['audio', 'video'];

const basename = (path: string) => path.split('/').pop() ?? path;

type PaneProps = {
  file: UniverseFile;
  files: UniverseFile[];
  onToggleTree?: () => void;
  reviewDraft?: PreviewDraft;
};

const iconButton = 'inline-flex h-7 w-7 shrink-0 items-center justify-center rounded text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]';

export function FilePreviewPane(props: PaneProps) {
  const [fullscreen, setFullscreen] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [source, setSource] = useState(false);
  const pane = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setFullscreen(false);
        return;
      }
      if (event.key !== 'f' || event.repeat || event.altKey || event.metaKey || event.ctrlKey || event.defaultPrevented) return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable || target.closest('input, textarea, select'))) return;
      const active = target instanceof Element && target.closest('[data-file-preview]');
      const visible = Array.from(document.querySelectorAll('[data-file-preview]')).find(el => el.getClientRects().length);
      if ((active || visible) !== pane.current) return;
      event.preventDefault();
      setFullscreen(f => !f);
    };
    window.addEventListener('keydown', shortcut);
    return () => window.removeEventListener('keydown', shortcut);
  }, []);

  return (
    <div ref={pane} data-file-preview="" className={fullscreen
      ? 'fixed inset-0 z-50 bg-[var(--background)] flex flex-col'
      : 'flex flex-col flex-1 h-full min-w-0 min-h-0'}>
      <Preview key={`${reloadKey}:${props.file.objectUrl}`} {...props} source={source} setSource={setSource} fullscreen={fullscreen}
        toggleFullscreen={() => setFullscreen(f => !f)} reload={() => setReloadKey(k => k + 1)} />
    </div>
  );
}

function HtmlPreview({ file, files, objectUrl, reviewDraft }: PaneProps & { objectUrl: string }) {
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const draft = useRef(reviewDraft);
  const [loaded, setLoaded] = useState(false);
  const pageDir = file.path.slice(0, file.path.lastIndexOf('/') + 1);

  useLayoutEffect(() => {
    draft.current = reviewDraft;
  }, [reviewDraft]);

  useLayoutEffect(() => {
    const controller = new AbortController();
    const respond = createPreviewBridgeResponder({
      files, pageDir, signal: controller.signal,
      postMessage: (reply, transfer) => iframeRef.current?.contentWindow?.postMessage(reply, '*', transfer),
    });
    const receive = (event: MessageEvent) => {
      if (event.source && event.source === iframeRef.current?.contentWindow)
        void respond(event.data, draft.current);
    };
    window.addEventListener('message', receive);
    return () => {
      controller.abort();
      window.removeEventListener('message', receive);
    };
  }, [files, pageDir]);

  useEffect(() => {
    if (loaded && draft.current && draft.current.draftRevision !== 0)
      iframeRef.current?.contentWindow?.postMessage({
        agentenv: 1, type: 'draftValuesLoaded', values: draft.current.getDraftValues(),
      }, '*');
  }, [loaded, reviewDraft?.draftRevision]);

  return (
    <div className="flex flex-1 min-h-0 flex-col" data-html-preview={file.path}>
      <div className="flex min-h-7 shrink-0 items-center gap-1.5 border-b border-[var(--border-subtle)] bg-[var(--background-tertiary)] px-3 text-[11px] text-[var(--muted-foreground)]">
        <AlertTriangle size={13} aria-hidden className="shrink-0 text-amber-600" />
        <span>Treat the page below as untrusted content; it can run code and read this object&apos;s files.</span>
      </div>
      <iframe ref={iframeRef} src={objectPreviewUrl(objectUrl)} title={file.path} sandbox="allow-scripts"
        referrerPolicy="no-referrer" onLoad={() => setLoaded(true)} className="w-full flex-1 min-h-0 border-0 bg-white" />
    </div>
  );
}

function Preview({
  file, files, reviewDraft, onToggleTree, source, setSource, fullscreen, toggleFullscreen, reload,
}: PaneProps & {
  source: boolean;
  setSource: (source: boolean) => void;
  fullscreen: boolean;
  toggleFullscreen: () => void;
  reload: () => void;
}) {
  const name = basename(file.path);
  const kind = previewKindFor(name, file.contentType);
  const objectUrl = file.objectUrl;
  const contentUrl = objectUrl ? objectContentUrl(objectUrl) : null;
  const renderedHtml = kind === 'html' && !source;
  const [sizeBytes, setSizeBytes] = useState<number | null>(null);
  const [text, setText] = useState<ObjectText | null>(null);
  const [onlyStart, setOnlyStart] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [manifestRead, setManifestRead] = useState<ManifestRead | null>(null);

  useEffect(() => {
    if (!objectUrl) return;
    let cancelled = false;
    (async () => {
      try {
        const res = await apiFetch(
          `${BACKEND_URL}/api/v1/objects/metadata?object_url=${encodeURIComponent(objectUrl)}`,
        );
        if (!res.ok) throw new Error(`metadata HTTP ${res.status}`);
        const size = ((await res.json()) as { size_bytes: number | null }).size_bytes ?? 0;
        if (cancelled) return;
        setSizeBytes(size);
        const url = objectContentUrl(objectUrl);
        if (kind === 'table' && size > LARGE_FILE_BYTES) {
          const start = await readObjectStart(url, TABLE_START_BYTES);
          if (cancelled) return;
          setOnlyStart(true);
          setText({ text: start, cutChars: 0 });
          return;
        }
        if (renderedHtml || size > LARGE_FILE_BYTES || !TEXT_KINDS.includes(kind)) return;
        const [read, manifest] = await Promise.all([
          readObjectText(url, kind === 'table' ? Infinity : undefined),
          name === RECORDING_MANIFEST
            ? readRecordingManifest(url, size)
            : Promise.resolve(null),
        ]);
        if (cancelled) return;
        setManifestRead(manifest);
        setText(read);
      } catch (e) {
        if (!cancelled)
          setError(e instanceof Error ? e.message : 'preview failed');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [objectUrl, kind, name, renderedHtml]);

  const recording = useMemo(
    () =>
      manifestRead?.manifest
        ? recordingPlan(manifestRead.manifest, file.path, files)
        : null,
    [manifestRead, file.path, files],
  );

  const tooLarge =
    !renderedHtml && !MEDIA_KINDS.includes(kind) &&
    kind !== 'table' &&
    sizeBytes !== null &&
    sizeBytes > LARGE_FILE_BYTES;
  const loading =
    TEXT_KINDS.includes(kind) && text === null && !error && !tooLarge;
  const format = tableFormat(name, file.contentType) ?? 'csv';

  return (
    <>
      <div className="h-10 min-h-[40px] shrink-0 border-b border-[var(--border-subtle)] bg-[var(--background-tertiary)] px-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {onToggleTree && !fullscreen && (
            <button type="button" title="Toggle file tree" className={iconButton} onClick={onToggleTree}>
              <PanelLeft size={15} />
            </button>
          )}
          <span title={file.path} className="font-mono text-xs text-[var(--foreground)] truncate">{file.path}</span>
          {sizeBytes !== null && (
            <span className="shrink-0 text-[11px] text-[var(--muted-foreground)]">{formatBytes(sizeBytes)}</span>
          )}
        </div>
        <div className="flex items-center shrink-0 gap-0.5">
          {RICH_KINDS.includes(kind) && contentUrl && (
            <div className="flex rounded-md border border-[var(--border)] p-0.5 mr-1 text-xs">
              {['Rendered', 'Source'].map(label => (
                <button key={label} type="button" aria-pressed={source === (label === 'Source')} onClick={() => setSource(label === 'Source')}
                  className={`rounded px-2 py-0.5 ${source === (label === 'Source') ? 'bg-[var(--background)] shadow-sm font-medium' : 'text-[var(--muted-foreground)]'}`}>
                  {label}
                </button>
              ))}
            </div>
          )}
          <button type="button" title="Reload preview" className={iconButton} onClick={reload}><RotateCw size={14} /></button>
          <button type="button" title={fullscreen ? 'Exit fullscreen (Esc)' : 'Fullscreen (f)'} className={iconButton} onClick={toggleFullscreen}>
            {fullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
          </button>
          {objectUrl && <a href={objectDownloadUrl(objectUrl)} download={name} className={iconButton} title={`Download ${name}`}><Download size={15} /></a>}
        </div>
      </div>
      {!contentUrl || !objectUrl ? (
        <p className="p-3 text-xs text-[var(--muted-foreground)]">This file is listed but not stored.</p>
      ) : renderedHtml ? (
        <HtmlPreview file={file} objectUrl={objectUrl} files={files} reviewDraft={reviewDraft} />
      ) : tooLarge ? (
        <p className="p-3 text-xs text-[var(--muted-foreground)]">
          File is {formatBytes(sizeBytes ?? 0)}, too large to preview in the browser. Use Download to save it.
        </p>
      ) : (
        <div className="flex-1 min-h-0 min-w-0 overflow-auto">
          {RICH_KINDS.includes(kind) && (
            text === null ? <ArtifactTextPreview loading={loading} text={null} error={error} />
              : source ? <pre className="min-h-full p-4 text-xs leading-5 font-mono">{textForPreview(text, kind)}</pre>
              : kind === 'markdown' ? (
                <article className="p-6 max-w-3xl mx-auto break-words">
                  <Markdown source={textForPreview(text, kind)} />
                </article>
              ) : <UnifiedDiff source={textForPreview(text, kind)} />
          )}
          {recording && <RecordingPlayer plan={recording} />}
          {manifestRead?.error && (
            <p className="text-xs text-[var(--muted-foreground)]">
              No recording player: {manifestRead.error}.
            </p>
          )}
          {kind === 'image' && <ArtifactImagePreview fullHeight contentUrl={contentUrl} />}
          {kind === 'pdf' && <ArtifactPdfPreview fullHeight contentUrl={contentUrl} />}
          {kind === 'docx' && sizeBytes !== null && (
            <ArtifactDocxPreview fullHeight objectUrl={objectUrl!} />
          )}
          {kind === 'xlsx' && sizeBytes !== null && (
            <ArtifactXlsxPreview fullHeight objectUrl={objectUrl!} />
          )}
          {kind === 'pptx' && sizeBytes !== null && (
            <ArtifactPptxPreview fullHeight objectUrl={objectUrl!} />
          )}
          {kind === 'video' && (
            <video
              src={contentUrl}
              controls
              preload="metadata"
              className="w-full h-full bg-black"
            />
          )}
          {kind === 'audio' && (
            <audio
              src={contentUrl}
              controls
              preload="metadata"
              className="w-full"
            />
          )}
          {(kind === 'text' || kind === 'json') && (
            <ArtifactTextPreview
              fullHeight
              loading={loading}
              text={text === null ? null : textForPreview(text, kind)}
              error={error}
            />
          )}
          {kind === 'table' &&
            (text === null ? (
              <ArtifactTextPreview
                loading={loading}
                text={null}
                error={error}
              />
            ) : (
              <TableView
                format={format}
                text={text.text}
                onlyStart={onlyStart}
                sizeBytes={sizeBytes}
              />
            ))}
          {kind === 'other' && (
            <p className="text-xs text-[var(--muted-foreground)]">
              No inline preview for this file type. Use Download to save it.
            </p>
          )}
          {error && !TEXT_KINDS.includes(kind) && (
            <p className="text-xs text-red-500">
              Could not read the file: {error}
            </p>
          )}
        </div>
      )}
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

export function Markdown({ source }: { source: string }) {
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

function UnifiedDiff({ source }: { source: string }) {
  let before = 0;
  let after = 0;
  return (
    <div className="min-w-full w-fit whitespace-pre font-mono text-xs leading-5" data-diff="">
      {source.split(/\r?\n/).map((line, i) => {
        const hunk = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
        if (hunk) {
          before = Number(hunk[1]);
          after = Number(hunk[2]);
        }
        const header = /^(diff --git |--- |\+\+\+ )/.test(line);
        const add = !header && line.startsWith('+');
        const remove = !header && line.startsWith('-');
        const context = line.startsWith(' ');
        const color = header ? 'bg-[var(--background-tertiary)] font-semibold'
          : line.startsWith('@@') ? 'bg-slate-100 text-sky-800'
          : add ? 'bg-[#ecfdf5] text-[#065f46]'
          : remove ? 'bg-[#fef2f2] text-[#991b1b]' : '';
        return (
          <div key={i} className={`pr-4 ${color}`} data-op={add ? 'add' : remove ? 'remove' : undefined}>
            <span className="inline-block text-right w-12 pr-2 opacity-60 select-none">{context || remove ? before++ : ''}</span>
            <span className="inline-block text-right w-12 pr-3 opacity-60 select-none">{context || add ? after++ : ''}</span>
            {line}
          </div>
        );
      })}
    </div>
  );
}

function TableView({
  format,
  text,
  onlyStart,
  sizeBytes,
}: {
  format: TableFormat;
  text: string;
  onlyStart: boolean;
  sizeBytes: number | null;
}) {
  const result = useMemo(() => {
    try {
      const table = onlyStart
        ? tablePreviewOfStart(format, text, TABLE_ROWS)
        : tablePreview(format, text, TABLE_ROWS);
      return { table, error: null };
    } catch (e) {
      return {
        table: null,
        error: e instanceof Error ? e.message : 'could not parse',
      };
    }
  }, [format, text, onlyStart]);
  if (!result.table) {
    return (
      <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
        Could not read the table ({result.error}). Use Download to fetch the
        file.
      </p>
    );
  }
  const { columns, rows, totalRows, badLines } = result.table;
  return (
    <div className="flex flex-col gap-1.5 min-w-0 h-full">
      <p className="text-xs text-[var(--muted-foreground)]">
        {totalRows === null
          ? `File is ${formatBytes(sizeBytes ?? 0)}, too large to read whole: the first ${rows.length} row${rows.length === 1 ? '' : 's'} of its start`
          : rows.length < totalRows
            ? `First ${rows.length} of ${totalRows} rows`
            : `${totalRows} row${totalRows === 1 ? '' : 's'}`}
        {badLines > 0
          ? ` · ${badLines} line${badLines === 1 ? '' : 's'} not JSON`
          : ''}
      </p>
      <div className="border-t border-[var(--border-subtle)] overflow-auto min-h-0 flex-1">
        <table className="min-w-full text-xs font-mono">
          <thead className="sticky top-0 bg-[var(--secondary)]">
            <tr>
              {columns.map((c, i) => (
                <th
                  key={i}
                  className="px-3 py-1.5 text-left font-semibold text-[var(--muted-foreground)] whitespace-nowrap"
                >
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r} className="border-t border-[var(--border)]">
                {row.map((cell, c) => (
                  <td
                    key={c}
                    className="px-3 py-1 align-top text-[var(--foreground)] whitespace-pre max-w-[24rem] overflow-hidden text-ellipsis"
                  >
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function RecordingPlayer({ plan }: { plan: RecordingPlan }) {
  const [current, setCurrent] = useState(0);
  const segment = plan.segments[current];
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2 flex-wrap text-xs text-[var(--muted-foreground)]">
        <span className="font-semibold uppercase tracking-wider">
          Recording
        </span>
        <span>
          {plan.segments.length === 0
            ? 'no segments to play'
            : `segment ${current + 1} of ${plan.segments.length}`}
        </span>
        {plan.missing > 0 && (
          <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200">
            {plan.missing} of {plan.total} segment{plan.total === 1 ? '' : 's'}{' '}
            missing
          </span>
        )}
      </div>
      {segment?.file.objectUrl && (
        <video
          key={segment.file.path}
          src={objectContentUrl(segment.file.objectUrl)}
          controls
          autoPlay={current > 0}
          preload="metadata"
          onEnded={() =>
            setCurrent(i => (i + 1 < plan.segments.length ? i + 1 : i))
          }
          className="max-w-full max-h-[600px] rounded border border-[var(--border)] bg-black"
        />
      )}
      {plan.segments.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {plan.segments.map((s, i) => (
            <button
              key={s.file.path}
              type="button"
              onClick={() => setCurrent(i)}
              title={s.file.path}
              className={`px-2 py-0.5 rounded text-xs font-mono transition-colors ${
                i === current
                  ? 'bg-[var(--secondary)] text-[var(--foreground)] font-medium'
                  : 'text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]'
              }`}
            >
              #{s.index}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
