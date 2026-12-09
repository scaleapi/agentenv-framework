/**
 * Smoke test for reading a recording manifest and lining its segments up with a Universe's files.
 *
 * Runner: npm run test:smoke
 */
import {
  RECORDING_MANIFEST,
  initialSelection,
  parseRecordingManifest,
  recordingPlan,
} from './recording';
import { buildFileTree, type UniverseFile } from './universe-files';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const file = (path: string): UniverseFile => ({
  path,
  objectUrl: `mem://rec/${path}`,
  contentType: 'video/mp4',
});

const manifest = JSON.stringify({
  recording_id: 'rec-1',
  ended_by: 'end',
  segments: [
    { index: 2, path: 'rec-1/2.mp4', uploaded: true },
    { index: 0, path: 'rec-1/0.mp4', uploaded: true },
    { index: 1, path: 'rec-1/1.mp4', uploaded: false, upload_error: 'refused' },
    { index: 3, path: 'rec-1/3.mp4', uploaded: true },
  ],
});

const parsed = parseRecordingManifest(manifest);
assert(
  parsed !== null,
  'a manifest with segments of index, path and uploaded is a recording',
);
assert(
  parseRecordingManifest('{"segments": "nope"}') === null,
  'segments that are not a list are not a recording',
);
assert(
  parseRecordingManifest('{"segments": [{"index": 0}]}') === null,
  'a segment without path or uploaded is not a recording',
);
assert(
  parseRecordingManifest('{"name": "pkg"}') === null,
  'any other manifest.json is not a recording',
);
assert(
  parseRecordingManifest('not json') === null,
  'text that is not JSON is not a recording',
);

// The universe a recording step stores keeps each segment at the top level, its `/` turned into `-`.
const flat = [
  file('manifest.json'),
  file('rec-1-3.mp4'),
  file('rec-1-0.mp4'),
  file('rec-1-2.mp4'),
];
const plan = recordingPlan(parsed!, 'manifest.json', flat);
assert(
  plan.segments.map(s => s.index).join(',') === '0,2,3',
  'uploaded segments play in index order',
);
assert(
  plan.segments[0]?.file.path === 'rec-1-0.mp4',
  'a segment is found by its flattened name',
);
assert(plan.total === 4, 'the plan knows how many segments the manifest lists');
assert(plan.missing === 1, 'a segment that was not uploaded counts as missing');

// Beside a manifest in a folder, a segment is found by its path from that folder.
const nested = [
  file('runs/a/manifest.json'),
  file('runs/a/rec-1/0.mp4'),
  file('runs/a/rec-1/2.mp4'),
];
const plan2 = recordingPlan(parsed!, 'runs/a/manifest.json', nested);
assert(
  plan2.segments.map(s => s.file.path).join(',') ===
    'runs/a/rec-1/0.mp4,runs/a/rec-1/2.mp4',
  'segments are found by their path beside the manifest',
);
assert(
  plan2.missing === 2,
  'an uploaded segment absent from the Universe also counts as missing',
);

// The Files view opens on a recording's manifest at the top of the Universe, else on its first file in tree order.
assert(
  RECORDING_MANIFEST === 'manifest.json',
  'a recording manifest is named manifest.json',
);
assert(
  initialSelection(buildFileTree(flat)) === 'manifest.json',
  'a top-level manifest is selected first',
);
assert(
  initialSelection(
    buildFileTree([file('b.txt'), file('docs/z.md'), file('docs/a.md')]),
  ) === 'docs/a.md',
  'with no manifest, the first file in tree order is selected',
);
assert(
  initialSelection(
    buildFileTree([file('runs/a/manifest.json'), file('z.txt')]),
  ) === 'runs/a/manifest.json',
  'a manifest inside a folder is not preferred over tree order',
);
assert(initialSelection([]) === null, 'an empty tree selects nothing');

if (failures > 0) {
  console.error(`\n${failures} recording assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll recording smoke tests passed.');
