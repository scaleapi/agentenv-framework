/**
 * Smoke test for the Files view's file list and tree, built from the Artifact route's answer.
 *
 * Runner: npm run test:smoke
 */
import {
  buildFileTree,
  universeFiles,
  universeServices,
  type FileTreeNode,
} from './universe-files';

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
    {
      filename: 'readme.md',
      object_url: 'mem://a/readme.md',
      content_type: 'text/markdown',
    },
    {
      filename: 'data/rows.csv',
      object_url: 'mem://a/rows.csv',
      content_type: 'text/csv',
    },
    {
      filename: 'data/deep/x.json',
      object_url: 'mem://a/x.json',
      content_type: null,
    },
    {
      filename: 'clip.mp4',
      object_url: 'mem://a/clip.mp4',
      content_type: 'video/mp4',
    },
  ],
};
const files = universeFiles(fileUniverse);
assert(files.length === 4, 'a file universe lists every file');
assert(
  files.find(f => f.path === 'data/rows.csv')?.objectUrl ===
    'mem://a/rows.csv' &&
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
        {
          filename: 'seed.json',
          artifact_id: 'f1',
          version: 2,
          content_type: 'application/json',
          object_url: 'mem://n/seed.json',
        },
      ],
    },
    { service_name: 'mail', artifact_id: 'svc-mail' },
  ],
  metadata_files: [
    {
      key: 'prompt',
      filename: 'prompt.txt',
      artifact_id: 'f2',
      version: 1,
      content_type: 'text/plain',
      object_url: 'mem://m/prompt.txt',
    },
  ],
};
assert(
  describe(buildFileTree(universeFiles(envUniverse))) ===
    'metadata/\n  prompt/\n    prompt.txt\nnotes/\n  seed.json\n',
  'an environment universe shows files under each service and metadata under metadata/<key>',
);
const seed = universeFiles(envUniverse).find(f => f.path === 'notes/seed.json');
const services = universeServices({
  type: 'environment_universe',
  services: [
    { ...envUniverse.services[0], service_name: 'help-desk', version: 3,
      environment_ref: { id: 'help', version: 4 },
      renderer: { kind: 'html', ref: 'app', filename: 'index.html', object_url: 'mem://app', env_id: 'help', env_version: 4 } },
    { service_name: 'kb', environment_name: 'knowledge-base', artifact_id: 'docs',
      renderer: { kind: 'view', ref: 'articles:2', object_url: null, filename: null } },
    { service_name: 'mail', artifact_id: 'mail' },
  ],
  metadata_files: envUniverse.metadata_files,
});
assert(services[0]?.displayName === 'Help Desk' && services[0].files.length === 1 &&
  services[0].files[0]?.path === 'seed.json' && services[0].renderer?.objectUrl === 'mem://app' &&
  services[0].version === 3 && services[0].environmentRef?.version === 4 && services[0].renderer.envVersion === 4,
  'an HTML renderer sees only its own files relative to the service root');
assert(services[1]?.displayName === 'Knowledge Base' && services[1].renderer?.ref === 'articles:2' &&
  services[1].files.length === 0 && services[2]?.renderer === null,
  'a stored view and a service without a renderer are both selectable');
assert(
  seed?.artifactId === 'f1' && seed?.version === 2,
  'a service file keeps its artifact id and version',
);

// Each Universe type carries only its own keys, so an answer may lack `files`, `services`, `services[].files` or
// `metadata_files`; an absent list has no files.
assert(
  universeFiles({
    type: 'service_universe',
    services: [{ service_name: 'notes', artifact_id: 'x' }],
  }).length === 0,
  'absent services[].files and metadata_files read as empty lists',
);
assert(universeFiles({}).length === 0, 'an answer with no lists has no files');

// A file whose reference points at no stored document is listed, with no object url.
const missing = universeFiles({
  services: [
    {
      service_name: 'db',
      files: [
        { filename: 'db-file', artifact_id: 'seeds/db-file', object_url: null },
      ],
    },
  ],
});
assert(
  missing.length === 1 &&
    missing[0]?.path === 'db/db-file' &&
    missing[0]?.objectUrl === null,
  'a file with no stored object is listed with a null object url',
);

// Leading, trailing and doubled slashes make no empty folders.
assert(
  describe(
    buildFileTree(
      universeFiles({ files: [{ filename: '/a//b.txt', object_url: 'u' }] }),
    ),
  ) === 'a/\n  b.txt\n',
  'empty path segments are dropped',
);

if (failures > 0) {
  console.error(`\n${failures} universe-files assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll universe-files smoke tests passed.');
