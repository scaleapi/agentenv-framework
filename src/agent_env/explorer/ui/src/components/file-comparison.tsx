import { useEffect, useMemo, useState } from 'react';
import { ScrollArea } from '@radix-ui/themes';
import { objectContentUrl } from './shared';
import { FilePreviewPane } from './file-preview-pane';
import { previewKindFor } from '../lib/file-kinds';
import { diffLines, diffStats, type LineDiff } from '../lib/text-diff';
import { readObjectText } from '../lib/text-preview';
import type { UniverseFile } from '../lib/universe-files';

const COMPARE_CHARS = 1024 * 1024;
const TEXT_KINDS = new Set(['text', 'json', 'table']);

export function DiffView({ diff, label }: { diff: LineDiff; label?: string }) {
  const { added, removed } = diffStats(diff);
  return (
    <div className="flex flex-col gap-1.5 min-w-0">
      <p className="text-xs text-[var(--muted-foreground)]">
        {label ? `${label} · ` : ''}
        {added === 0 && removed === 0
          ? 'No changes'
          : `${added} line${added === 1 ? '' : 's'} added, ${removed} removed`}
        {diff.coarse ? ' · compared line by line in place, the texts are large' : ''}
      </p>
      <ScrollArea
        scrollbars="both"
        style={{ maxHeight: 500 }}
        className="rounded border border-[var(--border)] bg-[var(--secondary)]"
      >
        <pre className="p-2 text-xs font-mono whitespace-pre" data-diff="">
          {diff.lines.map((line, i) => (
            <div
              key={i}
              data-op={line.op}
              className={
                line.op === 'add'
                  ? 'bg-emerald-50 text-emerald-900'
                  : line.op === 'remove'
                    ? 'bg-rose-50 text-rose-900'
                    : ''
              }
            >
              <span className="inline-block w-10 text-right pr-2 text-[var(--muted-foreground)] select-none">
                {line.before ?? ''}
              </span>
              <span className="inline-block w-10 text-right pr-2 text-[var(--muted-foreground)] select-none">
                {line.after ?? ''}
              </span>
              <span className="select-none">
                {line.op === 'add' ? '+ ' : line.op === 'remove' ? '- ' : '  '}
              </span>
              {line.text}
            </div>
          ))}
        </pre>
      </ScrollArea>
    </div>
  );
}

/** A file against an earlier version of it, by default the earlier round's: a line diff for text kinds, the two
 *  previews side by side for the rest. `against` names the earlier version, as in "since the previous round". */
export function FileComparison({
  file,
  previous,
  files,
  against = 'the previous round',
  beforeTitle = 'Previous round',
}: {
  file: UniverseFile;
  previous: UniverseFile;
  files: UniverseFile[];
  against?: string;
  beforeTitle?: string;
}) {
  const kind = previewKindFor(file.path.split('/').pop() ?? file.path, file.contentType);
  const textual = TEXT_KINDS.has(kind);
  const [texts, setTexts] = useState<{ before: string; after: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!textual || !file.objectUrl || !previous.objectUrl) return;
    let cancelled = false;
    Promise.all([
      readObjectText(objectContentUrl(previous.objectUrl), COMPARE_CHARS),
      readObjectText(objectContentUrl(file.objectUrl), COMPARE_CHARS),
    ])
      .then(([before, after]) => {
        if (!cancelled) setTexts({ before: before.text, after: after.text });
      })
      .catch(e => {
        if (!cancelled) setError(e instanceof Error ? e.message : 'could not read the files');
      });
    return () => {
      cancelled = true;
    };
  }, [textual, file.objectUrl, previous.objectUrl]);

  const diff = useMemo(() => (texts ? diffLines(texts.before, texts.after) : null), [texts]);

  if (!textual) {
    return (
      <div className="grid grid-cols-2 gap-3">
        <div className="min-w-0">
          <p className="text-xs text-[var(--muted-foreground)] mb-1">{beforeTitle}</p>
          <FilePreviewPane file={previous} files={files} />
        </div>
        <div className="min-w-0">
          <p className="text-xs text-[var(--muted-foreground)] mb-1">This round</p>
          <FilePreviewPane file={file} files={files} />
        </div>
      </div>
    );
  }
  if (error) return <p className="text-xs text-red-500">Could not compare: {error}</p>;
  if (!diff) return <p className="text-xs text-[var(--muted-foreground)]">Comparing…</p>;
  return <DiffView diff={diff} label={`${file.path} since ${against}`} />;
}
