/**
 * Smoke test for the first rows of a CSV, TSV or JSON Lines file, as the Files view's table shows them.
 *
 * Runner: npm run test:smoke
 */
import { tablePreview, tablePreviewOfStart } from './table-preview';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}
const same = (a: unknown, b: unknown) =>
  JSON.stringify(a) === JSON.stringify(b);

// CSV: a header, quoted cells with commas and newlines, CRLF, a blank line, a BOM.
const csv =
  '\uFEFFname,note\r\nada,"hello, world"\r\nbob,"two\nlines"\r\n\r\ncy,plain\r\n';
const c = tablePreview('csv', csv, 2);
assert(
  same(c.columns, ['name', 'note']),
  'CSV columns come from the header, BOM stripped',
);
assert(
  same(c.rows, [
    ['ada', 'hello, world'],
    ['bob', 'two\nlines'],
  ]),
  'CSV keeps quoted commas and newlines, and stops at the row limit',
);
assert(c.totalRows === 3, 'CSV counts every data row, skipping blank lines');

const ragged = tablePreview('csv', 'a,b\n1\n1,2,3\n', 10);
assert(
  same(ragged.rows, [
    ['1', ''],
    ['1', '2', '3'],
  ]),
  'a short CSV row is padded; a long one is kept',
);

const tsv = tablePreview('tsv', 'a\tb\n1\t2\n', 10);
assert(
  same(tsv.columns, ['a', 'b']) && same(tsv.rows, [['1', '2']]),
  'TSV splits on tabs',
);

// JSON Lines: objects become columns in order of first sight; other values go under "value".
const jsonl = [
  '{"id": 1, "text": "hi"}',
  '',
  '{"id": 2, "extra": {"k": true}}',
  'not json',
  '[1, 2]',
  '{"id": 3}',
].join('\n');
const j = tablePreview('jsonl', jsonl, 3);
assert(
  same(j.columns, ['id', 'text', 'extra', 'value']),
  'JSON Lines columns are the keys of the rows shown, in order',
);
assert(
  same(j.rows, [
    ['1', 'hi', '', ''],
    ['2', '', '{"k":true}', ''],
    ['', '', '', '[1,2]'],
  ]),
  'JSON Lines cells show scalars as text and nested values as JSON; a line that is not an object goes under value',
);
assert(j.totalRows === 4, 'JSON Lines counts every line that parses');
assert(
  j.badLines === 1,
  'JSON Lines counts the lines that are not JSON, and shows none of them',
);

const scalars = tablePreview('jsonl', '1\n"two"\n', 10);
assert(
  same(scalars.columns, ['value']) && same(scalars.rows, [['1'], ['two']]),
  'JSON Lines of plain values show one value column',
);

const empty = tablePreview('csv', '', 10);
assert(
  empty.totalRows === 0 && empty.columns.length === 0,
  'an empty file has no columns and no rows',
);

// The start of a large file: the last partial line is dropped and the total is unknown.
const start = tablePreviewOfStart('csv', 'a,b\n1,2\n3,4\n5,', 10);
assert(
  same(start.rows, [
    ['1', '2'],
    ['3', '4'],
  ]),
  'the start of a CSV drops its cut last line',
);
assert(start.totalRows === null, 'the start of a file has no total row count');

const quoted = tablePreviewOfStart('csv', 'a,b\n1,"x\ny"\n2,"long\nmo', 10);
assert(
  same(quoted.rows, [['1', 'x\ny']]),
  'a CSV cut inside a quoted cell drops the whole cut row',
);

const firstRows = tablePreviewOfStart('csv', 'a,b\n1,2\n3,4\n5,6\n7,', 2);
assert(
  same(firstRows.rows, [
    ['1', '2'],
    ['3', '4'],
  ]),
  'the start of a file shows at most the row limit',
);

const lines = tablePreviewOfStart('jsonl', '{"a": 1}\n{"a": 2}\n{"a": ', 10);
assert(
  same(lines.rows, [['1'], ['2']]) && lines.badLines === 0,
  'the start of a JSON Lines file drops its cut last line',
);

const tabs = tablePreviewOfStart('tsv', 'a\tb\n1\t2\n3', 10);
assert(same(tabs.rows, [['1', '2']]), 'the start of a TSV splits on tabs');

const oneLine = tablePreviewOfStart('csv', 'a,b,c', 10);
assert(
  oneLine.columns.length === 0 && oneLine.rows.length === 0,
  'a start with no whole line has no table',
);

if (failures > 0) {
  console.error(`\n${failures} table-preview assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll table-preview smoke tests passed.');
