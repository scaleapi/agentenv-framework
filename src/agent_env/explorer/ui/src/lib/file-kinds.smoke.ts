/**
 * Smoke test for choosing a previewer by file name and content type.
 *
 * Runner: npm run test:smoke
 */
import { classifyArtifact, previewKindFor } from './file-kinds';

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
  ['page.html', 'text/html', 'text'],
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
];
for (const [name, type, want] of cases) {
  const got = previewKindFor(name, type);
  assert(got === want, `${name} (${type ?? 'no type'}) → ${want}${got === want ? '' : `, got ${got}`}`);
}

// The run viewer's own classification is unchanged: CSV and JSON stay text there.
assert(classifyArtifact('rows.csv') === 'text', 'the run viewer still shows CSV as text');
assert(classifyArtifact('config.json') === 'text', 'the run viewer still shows JSON as text');
assert(classifyArtifact('clip.mp4') === 'other', 'the run viewer still offers video as a download');

if (failures > 0) {
  console.error(`\n${failures} file-kinds assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll file-kinds smoke tests passed.');
