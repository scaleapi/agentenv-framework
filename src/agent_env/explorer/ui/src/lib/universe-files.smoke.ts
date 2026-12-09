/**
 * Smoke test for the Files view's file list and tree, built from the Artifact route's answer.
 *
 * Runner: npm run test:smoke
 */
import { buildFileTree, universeFiles, type FileTreeNode } from './universe-files';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const describe = (nodes: FileTreeNode[], indent = ''): string =>
  nodes
    .map(n =>
      n.kind === 'folder'
        ? `${indent}${n.name}/\n${describe(n.children, `${indent}  `)}`
        : `${indent}${n.name}\n`,
    )
    .join('');

// A file universe: filenames may hold `/`, which makes folders.
const fileUniverse = {
  type: 'file_artifact_universe',
  files: [
    { filename: 'readme.md', object_url: 'mem://a/readme.md', content_type: 'text/markdown' },
    { filename: 'data/rows.csv', object_url: 'mem://a/rows.csv', content_type: 'text/csv' },
    { filename: 'data/deep/x.json', object_url: 'mem://a/x.json', content_type: null },
    { filename: 'clip.mp4', object_url: 'mem://a/clip.mp4', content_type: 'video/mp4' },
  ],
};
const files = universeFiles(fileUniverse);
assert(files.length === 4, 'a file universe lists every file');
assert(
  files.find(f => f.path === 'data/rows.csv')?.objectUrl === 'mem://a/rows.csv' &&
    files.find(f => f.path === 'data/rows.csv')?.contentType === 'text/csv',
  'a file keeps its object url and content type',
);
assert(
  describe(buildFileTree(files)) ===
    'data/\n  deep/\n    x.json\n  rows.csv\nclip.mp4\nreadme.md\n',
  'the tree puts folders first, then files, each sorted by name',
);
const rows = buildFileTree(files)
  .flatMap(n => (n.kind === 'folder' ? n.children : [n]))
  .find(n => n.name === 'rows.csv');
assert(rows?.path === 'data/rows.csv', 'a node carries its full path');

// An environment universe: files per service, and metadata files by key.
const envUniverse = {
  type: 'service_universe',
  services: [
    {
      service_name: 'notes',
      artifact_id: 'svc-notes',
      files: [
        { filename: 'seed.json', artifact_id: 'f1', version: 2, content_type: 'application/json', object_url: 'mem://n/seed.json' },
      ],
    },
    { service_name: 'mail', artifact_id: 'svc-mail' },
  ],
  metadata_files: [
    { key: 'prompt', filename: 'prompt.txt', artifact_id: 'f2', version: 1, content_type: 'text/plain', object_url: 'mem://m/prompt.txt' },
  ],
};
assert(
  describe(buildFileTree(universeFiles(envUniverse))) ===
    'metadata/\n  prompt/\n    prompt.txt\nnotes/\n  seed.json\n',
  'an environment universe shows files under each service and metadata under metadata/<key>',
);
const seed = universeFiles(envUniverse).find(f => f.path === 'notes/seed.json');
assert(seed?.artifactId === 'f1' && seed?.version === 2, 'a service file keeps its artifact id and version');

// Before the backend lists them, the keys are absent: no files, no error.
assert(
  universeFiles({ type: 'service_universe', services: [{ service_name: 'notes', artifact_id: 'x' }] }).length === 0,
  'missing services[].files and metadata_files read as empty lists',
);
assert(universeFiles({}).length === 0, 'an answer with no lists has no files');

// Leading, trailing and doubled slashes make no empty folders.
assert(
  describe(buildFileTree(universeFiles({ files: [{ filename: '/a//b.txt', object_url: 'u' }] }))) ===
    'a/\n  b.txt\n',
  'empty path segments are dropped',
);

if (failures > 0) {
  console.error(`\n${failures} universe-files assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll universe-files smoke tests passed.');
