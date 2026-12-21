/**
 * Smoke test for choosing a previewer by file name and content type.
 *
 * Runner: npm run test:smoke
 */
import { preferredFile, classifyArtifact, previewKindFor, tableFormat } from './file-kinds';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const cases: Array<[string, string | null, string]> = [
  ['notes.txt', null, 'text'],
  ['src/main.py', 'application/octet-stream', 'text'],
  ['Dockerfile', null, 'text'],
  ['page.html', null, 'html'],
  ['page.HTM', null, 'html'],
  ['page', 'text/html; charset=utf-8', 'html'],
  ['prompt.md', null, 'markdown'],
  ['README.markdown', null, 'markdown'],
  ['prompt', 'text/markdown', 'markdown'],
  ['changes.patch', null, 'diff'],
  ['changes.diff', null, 'diff'],
  ['changes', 'text/x-diff', 'diff'],
  ['config.json', 'application/json', 'json'],
  ['rows.csv', 'text/csv', 'table'],
  ['rows.tsv', null, 'table'],
  ['events.jsonl', null, 'table'],
  ['events.ndjson', null, 'table'],
  ['shot.PNG', null, 'image'],
  ['report.pdf', null, 'pdf'],
  ['letter.docx', null, 'docx'],
  ['sheet.xlsx', null, 'xlsx'],
  ['deck.pptx', null, 'pptx'],
  ['clip.mp4', 'video/mp4', 'video'],
  ['clip.webm', null, 'video'],
  ['voice.mp3', null, 'audio'],
  ['voice.wav', null, 'audio'],
  ['blob.bin', 'application/octet-stream', 'other'],
  ['archive.tar.gz', null, 'other'],
  // With no telling extension, the stored content type decides.
  ['segment-0', 'video/mp4', 'video'],
  ['recording', 'audio/ogg', 'audio'],
  ['picture', 'image/jpeg', 'image'],
  ['answer', 'application/json', 'json'],
  ['log', 'text/plain', 'text'],
  ['doc', 'application/pdf', 'pdf'],
  ['rows', 'text/csv', 'table'],
  ['rows', 'text/tab-separated-values', 'table'],
  ['events', 'application/x-ndjson', 'table'],
  ['events', 'application/jsonl; charset=utf-8', 'table'],
];
for (const [name, type, want] of cases) {
  const got = previewKindFor(name, type);
  assert(
    got === want,
    `${name} (${type ?? 'no type'}) → ${want}${got === want ? '' : `, got ${got}`}`,
  );
}

const roots = ['README.md', 'prompt.md', 'result.html', 'reviewer_overview.html', 'overview.html', 'index.html'];
roots.forEach((expected, i) => {
  assert(preferredFile(['nested/index.html', ...roots.slice(0, i + 1)]) === expected, `prefers ${expected}`);
});
assert(preferredFile(['manifest.json', 'nested/index.html']) === null, 'other files defer to the tree selection');

// A table's format comes from its extension, else from its content type.
const formats: Array<[string, string | null, string | null]> = [
  ['rows.csv', null, 'csv'],
  ['rows.TSV', 'text/csv', 'tsv'],
  ['events.ndjson', null, 'jsonl'],
  ['rows', 'text/tab-separated-values', 'tsv'],
  ['events', 'application/x-ndjson', 'jsonl'],
  ['events', 'application/jsonl', 'jsonl'],
  ['rows', 'text/csv', 'csv'],
  ['notes', 'text/plain', null],
];
for (const [name, type, want] of formats) {
  const got = tableFormat(name, type);
  assert(
    got === want,
    `table format of ${name} (${type ?? 'no type'}) is ${want}${got === want ? '' : `, got ${got}`}`,
  );
}

// The run viewer's classification shows CSV and JSON as text and offers video as a download.
assert(
  classifyArtifact('rows.csv') === 'text',
  'the run viewer shows CSV as text',
);
assert(
  classifyArtifact('config.json') === 'text',
  'the run viewer shows JSON as text',
);
assert(
  classifyArtifact('clip.mp4') === 'other',
  'the run viewer offers video as a download',
);

if (failures > 0) {
  console.error(`\n${failures} file-kinds assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll file-kinds smoke tests passed.');
