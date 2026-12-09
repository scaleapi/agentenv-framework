/**
 * Smoke test for the first rows of a CSV, TSV or JSON Lines file, as the Files view's table shows them.
 *
 * Runner: npm run test:smoke
 */
import { tablePreview } from './table-preview';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

// CSV: a header, quoted cells with commas and newlines, CRLF, a blank line, a BOM.
const csv = '﻿name,note\r\nada,"hello, world"\r\nbob,"two\nlines"\r\n\r\ncy,plain\r\n';
const c = tablePreview('people.csv', csv, 2);
assert(same(c.columns, ['name', 'note']), 'CSV columns come from the header, BOM stripped');
assert(same(c.rows, [['ada', 'hello, world'], ['bob', 'two\nlines']]), 'CSV keeps quoted commas and newlines, and stops at the row limit');
assert(c.totalRows === 3, 'CSV counts every data row, skipping blank lines');

const ragged = tablePreview('r.csv', 'a,b\n1\n1,2,3\n', 10);
assert(same(ragged.rows, [['1', ''], ['1', '2', '3']]), 'a short CSV row is padded; a long one is kept');

const tsv = tablePreview('t.tsv', 'a\tb\n1\t2\n', 10);
assert(same(tsv.columns, ['a', 'b']) && same(tsv.rows, [['1', '2']]), 'TSV splits on tabs');

// JSON Lines: objects become columns in order of first sight; other values go under "value".
const jsonl = [
  '{"id": 1, "text": "hi"}',
  '',
  '{"id": 2, "extra": {"k": true}}',
  'not json',
  '[1, 2]',
  '{"id": 3}',
].join('\n');
const j = tablePreview('events.jsonl', jsonl, 3);
assert(same(j.columns, ['id', 'text', 'extra', 'value']), 'JSON Lines columns are the keys of the rows shown, in order');
assert(
  same(j.rows, [['1', 'hi', '', ''], ['2', '', '{"k":true}', ''], ['', '', '', '[1,2]']]),
  'JSON Lines cells show scalars as text and nested values as JSON; a line that is not an object goes under value',
);
assert(j.totalRows === 4, 'JSON Lines counts every line that parses');
assert(j.badLines === 1, 'JSON Lines counts the lines that are not JSON, and shows none of them');

const scalars = tablePreview('n.ndjson', '1\n"two"\n', 10);
assert(same(scalars.columns, ['value']) && same(scalars.rows, [['1'], ['two']]), 'JSON Lines of plain values show one value column');

const empty = tablePreview('e.csv', '', 10);
assert(empty.totalRows === 0 && empty.columns.length === 0, 'an empty file has no columns and no rows');

if (failures > 0) {
  console.error(`\n${failures} table-preview assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll table-preview smoke tests passed.');
