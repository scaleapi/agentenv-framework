import { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { BACKEND_URL, apiFetch, objectContentUrl } from './shared';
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
import { previewKindFor, type PreviewKind } from '../lib/file-kinds';
import { tablePreview } from '../lib/table-preview';
import {
  parseRecordingManifest,
  recordingPlan,
  type RecordingPlan,
} from '../lib/recording';
import type { UniverseFile } from '../lib/universe-files';

const TEXT_PREVIEW_BYTES = 64 * 1024;
const TABLE_ROWS = 50;
const READS_TEXT: PreviewKind[] = ['text', 'json', 'table'];
const STREAMS: PreviewKind[] = ['audio', 'video'];

const basename = (path: string) => path.split('/').pop() ?? path;

export function FilePreviewPane({
  file,
  files,
}: {
  file: UniverseFile;
  files: UniverseFile[];
}) {
  const name = basename(file.path);
  const kind = previewKindFor(name, file.contentType);
  const objectUrl = file.objectUrl;
  const contentUrl = objectUrl ? objectContentUrl(objectUrl) : null;
  const [sizeBytes, setSizeBytes] = useState<number | null>(null);
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!objectUrl || STREAMS.includes(kind)) return;
    let cancelled = false;
    (async () => {
      try {
        const res = await apiFetch(
          `${BACKEND_URL}/api/v1/objects/metadata?object_url=${encodeURIComponent(objectUrl)}`,
        );
        if (!res.ok) throw new Error(`metadata HTTP ${res.status}`);
        const size =
          ((await res.json()) as { size_bytes: number | null }).size_bytes ?? 0;
        if (cancelled) return;
        setSizeBytes(size);
        if (size > LARGE_FILE_BYTES || !READS_TEXT.includes(kind)) return;
        const body = await fetch(objectContentUrl(objectUrl));
        if (!body.ok) throw new Error(`HTTP ${body.status}`);
        const content = await body.text();
        if (!cancelled) setText(content);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : 'preview failed');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [objectUrl, kind]);

  const recording = useMemo(() => {
    if (name !== 'manifest.json' || text === null) return null;
    const manifest = parseRecordingManifest(text);
    return manifest ? recordingPlan(manifest, file.path, files) : null;
  }, [name, text, file.path, files]);

  const tooLarge =
    !STREAMS.includes(kind) && sizeBytes !== null && sizeBytes > LARGE_FILE_BYTES;
  const loading = READS_TEXT.includes(kind) && text === null && !error && !tooLarge;

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <div className="flex items-center justify-between gap-3 px-3.5 py-2 rounded-lg bg-[var(--secondary)]">
        <div className="flex flex-col min-w-0">
          <span className="font-mono text-sm text-[var(--foreground)] truncate">
            {file.path}
          </span>
          <span className="text-[var(--muted-foreground)] font-mono text-xs truncate">
            {file.artifactId ?? ''}
            {file.version != null ? ` v${file.version}` : ''}
            {file.contentType ? ` · ${file.contentType}` : ''}
            {sizeBytes !== null ? ` · ${formatBytes(sizeBytes)}` : ''}
          </span>
        </div>
        {contentUrl && (
          <a
            href={contentUrl}
            download={name}
            className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded text-xs text-[var(--muted-foreground)] hover:text-[var(--foreground)] hover:bg-[var(--accent)] transition-colors"
            title={`Download ${name}`}
          >
            <Download size={12} />
            Download
          </a>
        )}
      </div>

      {!contentUrl ? (
        <p className="text-xs text-[var(--muted-foreground)]">
          This file has no stored object to preview.
        </p>
      ) : tooLarge ? (
        <p className="text-xs text-[var(--muted-foreground)]">
          File is {formatBytes(sizeBytes ?? 0)}, too large to preview in the
          browser. Use Download to save it.
        </p>
      ) : (
        <>
          {recording && <RecordingPlayer plan={recording} />}
          {kind === 'image' && <ArtifactImagePreview contentUrl={contentUrl} />}
          {kind === 'pdf' && <ArtifactPdfPreview contentUrl={contentUrl} />}
          {kind === 'docx' && sizeBytes !== null && (
            <ArtifactDocxPreview objectUrl={objectUrl!} />
          )}
          {kind === 'xlsx' && sizeBytes !== null && (
            <ArtifactXlsxPreview objectUrl={objectUrl!} />
          )}
          {kind === 'pptx' && sizeBytes !== null && (
            <ArtifactPptxPreview objectUrl={objectUrl!} />
          )}
          {kind === 'video' && (
            <video
              src={contentUrl}
              controls
              preload="metadata"
              className="max-w-full max-h-[600px] rounded border border-[var(--border)] bg-black"
            />
          )}
          {kind === 'audio' && (
            <audio src={contentUrl} controls preload="metadata" className="w-full" />
          )}
          {(kind === 'text' || kind === 'json') && (
            <ArtifactTextPreview
              loading={loading}
              text={text === null ? null : textForPreview(text, kind)}
              error={error}
            />
          )}
          {kind === 'table' &&
            (text === null ? (
              <ArtifactTextPreview loading={loading} text={null} error={error} />
            ) : (
              <TablePreviewView filename={name} text={text} />
            ))}
          {kind === 'other' && (
            <p className="text-xs text-[var(--muted-foreground)]">
              No inline preview for this file type. Use Download to save it.
            </p>
          )}
          {error && !READS_TEXT.includes(kind) && (
            <p className="text-xs text-red-500">Could not read the file: {error}</p>
          )}
        </>
      )}
    </div>
  );
}

function textForPreview(text: string, kind: PreviewKind): string {
  if (kind === 'json' && text.length <= TEXT_PREVIEW_BYTES) {
    try {
      return JSON.stringify(JSON.parse(text), null, 2);
    } catch {
      return text;
    }
  }
  return text.length > TEXT_PREVIEW_BYTES
    ? `${text.slice(0, TEXT_PREVIEW_BYTES)}\n\n…[truncated, ${
        text.length - TEXT_PREVIEW_BYTES
      } more bytes; use Download for the full file]`
    : text;
}

function TablePreviewView({ filename, text }: { filename: string; text: string }) {
  const result = useMemo(() => {
    try {
      return { table: tablePreview(filename, text, TABLE_ROWS), error: null };
    } catch (e) {
      return { table: null, error: e instanceof Error ? e.message : 'could not parse' };
    }
  }, [filename, text]);
  if (!result.table) {
    return (
      <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
        Could not read the table ({result.error}). Use Download to fetch the file.
      </p>
    );
  }
  const { columns, rows, totalRows, badLines } = result.table;
  return (
    <div className="flex flex-col gap-1.5 min-w-0">
      <p className="text-xs text-[var(--muted-foreground)]">
        {rows.length < totalRows
          ? `First ${rows.length} of ${totalRows} rows`
          : `${totalRows} row${totalRows === 1 ? '' : 's'}`}
        {badLines > 0 ? ` · ${badLines} line${badLines === 1 ? '' : 's'} not JSON` : ''}
      </p>
      <div className="rounded-lg border border-[var(--border)] overflow-auto max-h-[500px]">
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
        <span className="font-semibold uppercase tracking-wider">Recording</span>
        <span>
          {plan.segments.length === 0
            ? 'no segments to play'
            : `segment ${current + 1} of ${plan.segments.length}`}
        </span>
        {plan.missing > 0 && (
          <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200">
            {plan.missing} of {plan.total} segment{plan.total === 1 ? '' : 's'} missing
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
