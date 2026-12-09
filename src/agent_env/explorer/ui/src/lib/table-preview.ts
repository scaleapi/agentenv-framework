/** The first rows of a CSV, TSV or JSON Lines file, with the count of all its rows, for a table preview. */
import { parseAllRows } from './csv-seeds';
import { extensionOf } from './file-kinds';

export type TablePreview = {
  columns: string[];
  rows: string[][];
  totalRows: number;
  badLines: number;
};

function delimited(text: string, delimiter: string, limit: number): TablePreview {
  const all = parseAllRows(text, delimiter);
  if (all.length === 0) return { columns: [], rows: [], totalRows: 0, badLines: 0 };
  const columns = all[0]![0].map((c, i) => (i === 0 ? c.replace(/^﻿/, '') : c).trim());
  const rows = all.slice(1, limit + 1).map(([cells]) =>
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

export function tablePreview(filename: string, text: string, limit: number): TablePreview {
  const ext = extensionOf(filename);
  if (ext === 'jsonl' || ext === 'ndjson') return jsonLines(text, limit);
  return delimited(text, ext === 'tsv' ? '\t' : ',', limit);
}
