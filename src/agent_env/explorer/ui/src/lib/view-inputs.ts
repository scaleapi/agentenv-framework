/** A view's declared inputs as the host reads them: only files in the scope of what the view draws, parsed as the view
 *  declared, tables handed over up to a row limit with their full count, and further pages served to `load()`. */
import { tablePreview } from './table-preview';
import type { UniverseFile } from './universe-files';
import type { ViewInput } from './view-schema';

export const DEFAULT_ROWS = 500;
export const MAX_PAGE_ROWS = 500;
export const MAX_INPUT_CHARS = 4 * 1024 * 1024;

export type TableInput = { columns: string[]; rows: string[][]; total: number; badLines: number };
export type InputScope = { files: UniverseFile[]; previous?: UniverseFile[] };

const tabular = (declared: ViewInput) => declared.as === 'csv' || declared.as === 'jsonl';

/** The file in scope ``declared`` reads, or null: one listed for what the view draws, or for its earlier round. */
export function inputFile(declared: ViewInput, scope: InputScope): UniverseFile | null {
  const list = declared.round === 'previous' ? (scope.previous ?? []) : scope.files;
  return list.find(f => f.path === declared.ref && f.objectUrl) ?? null;
}

function table(declared: ViewInput, text: string, limit: number): TableInput {
  const t = tablePreview(declared.as === 'jsonl' ? 'jsonl' : 'csv', text, limit);
  return { columns: t.columns, rows: t.rows, total: t.totalRows ?? t.rows.length, badLines: t.badLines };
}

function base64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary);
}

/** The value a view's script sees for ``declared``, read from ``text``. */
export function parseInput(declared: ViewInput, text: string): unknown {
  if (tabular(declared)) return table(declared, text, declared.limit ?? DEFAULT_ROWS);
  if (declared.as === 'json') return JSON.parse(text) as unknown;
  if (declared.as === 'bytes') return { size: new TextEncoder().encode(text).length, base64: base64(text) };
  return text;
}

/** One page of a tabular input for ``load(input, {offset, limit})``, at most MAX_PAGE_ROWS rows. */
export function pageOf(
  text: string,
  declared: ViewInput,
  offset: number,
  limit: number,
): TableInput & { offset: number } {
  const start = Math.max(0, Math.floor(Number(offset) || 0));
  const count = Math.min(MAX_PAGE_ROWS, Math.max(1, Math.floor(Number(limit) || 50)));
  const whole = table(declared, text, start + count);
  return { ...whole, rows: whole.rows.slice(start, start + count), offset: start };
}

export const isTabular = tabular;
