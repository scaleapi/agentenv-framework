/**
 * Smoke test for how the view host reads a view's declared inputs and serves `load()` pages of them.
 *
 * Runner: npm run test:smoke
 */
import {
  DEFAULT_ROWS,
  MAX_PAGE_ROWS,
  inputFile,
  pageOf,
  parseInput,
  type TableInput,
} from './view-inputs';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const csv = parseInput({ ref: 'data.csv', as: 'csv' }, 'plan,cost\n"Plan A, revised",10\nPlan B,20\n') as TableInput;
assert(csv.columns.join('|') === 'plan|cost', 'a CSV has its header as columns');
assert(csv.rows[0]?.[0] === 'Plan A, revised' && csv.total === 2, 'quoted cells and the row count');

const jsonl = parseInput(
  { ref: 'crm/accounts.jsonl', as: 'jsonl' },
  '{"id":"a1","name":"Alder Freight","amount":42000}\n{"id":"a2","name":"Birch Labs","amount":9000,"tier":"gold"}\nnot json\n',
) as TableInput;
assert(jsonl.columns.join('|') === 'id|name|amount|tier', 'JSON Lines take every key as a column');
assert(jsonl.rows[0]?.[2] === '42000' && jsonl.rows[0]?.[3] === '', 'cells are text, missing ones empty');
assert(jsonl.total === 2 && jsonl.badLines === 1, 'a line that is not JSON is counted, not read');

const many = Array.from({ length: 1200 }, (_, i) => `r${i},${i}`).join('\n');
const limited = parseInput({ ref: 'big.csv', as: 'csv', limit: 50 }, `a,b\n${many}`) as TableInput;
assert(limited.rows.length === 50 && limited.total === 1200, 'limit caps the rows handed over, total counts them all');
const defaulted = parseInput({ ref: 'big.csv', as: 'csv' }, `a,b\n${many}`) as TableInput;
assert(defaulted.rows.length === DEFAULT_ROWS, `without a limit, the first ${DEFAULT_ROWS} rows`);

const page = pageOf(`a,b\n${many}`, { ref: 'big.csv', as: 'csv' }, 1000, 5000);
assert(page.offset === 1000 && page.rows.length === 200 && page.rows[0]?.[0] === 'r1000', 'a page starts at its offset');
const capped = pageOf(`a,b\n${many}`, { ref: 'big.csv', as: 'csv' }, 0, 5000);
assert(capped.rows.length === MAX_PAGE_ROWS, `a page is at most ${MAX_PAGE_ROWS} rows`);

assert(parseInput({ ref: 'r.md', as: 'text' }, '# hi') === '# hi', 'text is the text');
const json = parseInput({ ref: 'x.json', as: 'json' }, '{"a":[1,2]}') as { a: number[] };
assert(json.a[1] === 2, 'JSON is parsed');
const bytes = parseInput({ ref: 'x.bin', as: 'bytes' }, 'AB') as { size: number; base64: string };
assert(bytes.size === 2 && bytes.base64 === 'QUI=', 'bytes are handed over as base64');

const files = [
  { path: 'report.md', objectUrl: 'file:///s/2/report.md', contentType: 'text/markdown' },
  { path: 'data.csv', objectUrl: 'file:///s/2/data.csv', contentType: 'text/csv' },
];
const previous = [{ path: 'report.md', objectUrl: 'file:///s/1/report.md', contentType: 'text/markdown' }];
assert(inputFile({ ref: 'report.md', as: 'text' }, { files, previous })?.objectUrl === 'file:///s/2/report.md', 'an input reads the file in scope');
assert(
  inputFile({ ref: 'report.md', as: 'text', round: 'previous' }, { files, previous })?.objectUrl === 'file:///s/1/report.md',
  'round: previous reads the earlier round',
);
assert(inputFile({ ref: 'data.csv', as: 'csv', round: 'previous' }, { files, previous }) === null, 'a file new this round has no previous version');
assert(inputFile({ ref: 'secret.txt', as: 'text' }, { files, previous }) === null, 'a file out of scope is never read');

if (failures > 0) {
  console.error(`\n${failures} view-inputs assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll view-inputs smoke tests passed.');
