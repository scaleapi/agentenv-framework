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
import type { UniverseFile } from '../lib/universe-files';

const TABLE_ROWS = 50;
const TABLE_START_BYTES = 256 * 1024;
const TEXT_KINDS: PreviewKind[] = ['text', 'json', 'table'];
const MEDIA_KINDS: PreviewKind[] = ['audio', 'video'];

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
  const [text, setText] = useState<ObjectText | null>(null);
  const [onlyStart, setOnlyStart] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [manifestRead, setManifestRead] = useState<ManifestRead | null>(null);

  useEffect(() => {
    if (!objectUrl || MEDIA_KINDS.includes(kind)) return;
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
        const url = objectContentUrl(objectUrl);
        if (kind === 'table' && size > LARGE_FILE_BYTES) {
          const start = await readObjectStart(url, TABLE_START_BYTES);
          if (cancelled) return;
          setOnlyStart(true);
          setText({ text: start, cutChars: 0 });
          return;
        }
        if (size > LARGE_FILE_BYTES || !TEXT_KINDS.includes(kind)) return;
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
  }, [objectUrl, kind, name]);

  const recording = useMemo(
    () =>
      manifestRead?.manifest
        ? recordingPlan(manifestRead.manifest, file.path, files)
        : null,
    [manifestRead, file.path, files],
  );

  const tooLarge =
    !MEDIA_KINDS.includes(kind) &&
    kind !== 'table' &&
    sizeBytes !== null &&
    sizeBytes > LARGE_FILE_BYTES;
  const loading =
    TEXT_KINDS.includes(kind) && text === null && !error && !tooLarge;
  const format = tableFormat(name, file.contentType) ?? 'csv';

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
          This file is listed in the Universe but not stored, so there is
          nothing to preview or download.
        </p>
      ) : tooLarge ? (
        <p className="text-xs text-[var(--muted-foreground)]">
          File is {formatBytes(sizeBytes ?? 0)}, too large to preview in the
          browser. Use Download to save it.
        </p>
      ) : (
        <>
          {recording && <RecordingPlayer plan={recording} />}
          {manifestRead?.error && (
            <p className="text-xs text-[var(--muted-foreground)]">
              No recording player: {manifestRead.error}.
            </p>
          )}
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
            <audio
              src={contentUrl}
              controls
              preload="metadata"
              className="w-full"
            />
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
        </>
      )}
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
    <div className="flex flex-col gap-1.5 min-w-0">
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
