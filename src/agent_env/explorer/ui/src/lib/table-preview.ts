/** The first rows of a CSV, TSV or JSON Lines file, with the count of all its rows, for a table preview; or the first
 *  rows of a large file's start, whose total is unknown. */
import { parseAllRows } from './csv-seeds';
import type { TableFormat } from './file-kinds';

export type TablePreview = {
  columns: string[];
  rows: string[][];
  totalRows: number | null;
  badLines: number;
};

function delimited(
  text: string,
  delimiter: string,
  limit: number,
): TablePreview {
  const all = parseAllRows(text, delimiter);
  if (all.length === 0)
    return { columns: [], rows: [], totalRows: 0, badLines: 0 };
  const columns = all[0]![0].map((c, i) =>
    (i === 0 ? c.replace(/^\uFEFF/, '') : c).trim(),
  );
  const rows = all
    .slice(1, limit + 1)
    .map(([cells]) =>
      cells.length < columns.length
        ? [...cells, ...Array<string>(columns.length - cells.length).fill('')]
        : cells,
    );
  return { columns, rows, totalRows: all.length - 1, badLines: 0 };
}

const cellText = (value: unknown): string =>
  value === null || value === undefined
    ? ''
    : typeof value === 'object'
      ? JSON.stringify(value)
      : String(value);

function jsonLines(text: string, limit: number): TablePreview {
  const parsed: unknown[] = [];
  let badLines = 0;
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      parsed.push(JSON.parse(line));
    } catch {
      badLines += 1;
    }
  }
  const shown = parsed.slice(0, limit);
  const isRecord = (v: unknown): v is Record<string, unknown> =>
    !!v && typeof v === 'object' && !Array.isArray(v);
  const columns: string[] = [];
  for (const v of shown) {
    for (const key of isRecord(v) ? Object.keys(v) : ['value']) {
      if (!columns.includes(key)) columns.push(key);
    }
  }
  const rows = shown.map(v =>
    columns.map(col =>
      isRecord(v) ? cellText(v[col]) : col === 'value' ? cellText(v) : '',
    ),
  );
  return { columns, rows, totalRows: parsed.length, badLines };
}

export function tablePreview(
  format: TableFormat,
  text: string,
  limit: number,
): TablePreview {
  if (format === 'jsonl') return jsonLines(text, limit);
  return delimited(text, format === 'tsv' ? '\t' : ',', limit);
}

/** The text up to its last line break that is not inside a quoted cell. */
function wholeLines(text: string, quoted: boolean): string {
  let inQuotes = false;
  let end = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted && ch === '"') inQuotes = !inQuotes;
    else if (ch === '\n' && !inQuotes) end = i + 1;
  }
  return text.slice(0, end);
}

export function tablePreviewOfStart(
  format: TableFormat,
  start: string,
  limit: number,
): TablePreview {
  const table = tablePreview(
    format,
    wholeLines(start, format !== 'jsonl'),
    limit,
  );
  return { ...table, totalRows: null };
}
