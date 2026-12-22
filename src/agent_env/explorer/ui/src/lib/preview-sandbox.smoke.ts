/**
 * Guard the containment on the artifact previews.
 *
 * The docx/xlsx/pptx previews render agent-produced bytes inside an unauthenticated
 * control-plane origin. docx-preview assigns a raw `w:sym w:char` into `innerHTML`,
 * which needs no click; measured against a crafted file, the payload fires in a plain
 * container and does not fire inside the sandboxed frame. The `<img>` is still created
 * either way — what the sandbox removes is execution, not the markup.
 *
 * Only the HTML preview can run scripts. Its opaque origin keeps it separate from the host.
 *
 * It does NOT guard the containment as a whole, and should not be read as doing so.
 * docx-preview and pptx-preview both parse attacker-controlled markup in the host
 * document and only stay safe because they append into the frame synchronously — see
 * the `prepareSandboxDoc` docstring. A dependency bump can re-open the hole with this
 * file still green, which is why those two versions are pinned exactly in
 * package.json. Catching that needs a real render of a crafted file, not a grep.
 *
 * Runner: npm run test:smoke
 */
import * as fs from 'fs';
import * as path from 'path';

const SRC = path.join(__dirname, '..');
const SELF = path.basename(__filename);

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

// Every source file under src/ is scanned, so a frame added or moved anywhere stays
// guarded. This file is left out: its patterns and prose name frames it does not render.
const all = (fs.readdirSync(SRC, { recursive: true }) as string[])
  .filter(f => /\.tsx?$/.test(f) && path.basename(f) !== SELF)
  .sort()
  .map(f => ({ file: f, src: fs.readFileSync(path.join(SRC, f), 'utf-8') }));
const sources = all.filter(({ src }) => /<iframe\s/.test(src));
const src = sources.map(s => s.src).join('\n');

// A frame built in code carries its sandbox where no scan can read it, so none may be.
const built = all
  .filter(({ src }) => /createElement\(\s*['"`]iframe['"`]/i.test(src))
  .map(({ file }) => file);
assert(
  built.length === 0,
  `no file makes a frame with createElement('iframe')${built.length ? `: ${built.join(', ')}` : ''}`,
);

// Scan the <iframe ...> tags themselves rather than grepping for `sandbox=` anywhere
// in the file: the docstrings discuss sandbox values in prose, and matching those
// would both inflate the count and let a real unsandboxed frame hide behind them.
const frames = sources.flatMap(({ file, src }) => {
  const tags = [...src.matchAll(/<iframe\b([\s\S]*?)\/>/g)].map(m => m[1] ?? '');
  const opened = (src.match(/<iframe\s/g) ?? []).length;
  assert(opened === tags.length, `${file}: every <iframe> is a self-closing tag the scan can read`);
  return tags.map(tag => ({ file, tag }));
});
const sandboxOf = (tag: string): string | null => {
  const m = tag.match(/\ssandbox="([^"]*)"/);
  return m ? (m[1] ?? '') : null;
};

const hostFrames = frames.filter(({ file }) => file.startsWith(path.join('components', 'view-host') + path.sep));
assert(
  hostFrames.length === 1 && /\ssandbox=""(?:\s|$)/.test(hostFrames[0]!.tag) && !hostFrames[0]!.tag.includes('{...'),
  'the view host has one literal iframe with sandbox=""',
);

assert(frames.length >= 4, `found ${frames.length} preview frames (>= 4)`);
const pane = path.join('components', 'file-preview-pane.tsx');
assert(frames.filter(frame => frame.file === pane).length === 1, 'the file pane has one HTML preview iframe');

for (const { file, tag } of frames) {
  const value = sandboxOf(tag);
  const label = `${file} ${(tag.match(/title="([^"]*)"/)?.[1] ?? 'untitled').trim()}`;
  assert(value !== null && !/\{\s*\.\.\./.test(tag), `${label} has a literal sandbox without overrides`);
  assert(!(value?.includes('allow-scripts') && value.includes('allow-same-origin')),
    `${label} never grants scripts and same origin together`);
  if (file === pane) {
    assert(value === 'allow-scripts', 'the HTML preview grants only scripts');
    assert(/\sreferrerPolicy="no-referrer"/.test(tag), 'the HTML preview omits the referrer');
    assert(/\ssrc=\{objectPreviewUrl\(objectUrl\)\}/.test(tag), 'the HTML preview loads the preview endpoint');
  } else {
    assert(value !== null && ['', 'allow-same-origin', 'allow-popups'].includes(value),
      `${label} has an expected scriptless sandbox`);
  }
}

// Only the view host starts a Worker, and only the view runtime, which the explorer serves under a policy of its own
// that allows no network. Any other worker would run under the explorer's page policy, which reaches its own API.
const VIEW_RUNTIME_CLIENT = path.join('components', 'view-host', 'runtime.ts');
const workers = all
  .filter(({ src }) => /new\s+(?:Shared)?Worker\s*\(/.test(src))
  .map(({ file }) => file);
assert(
  workers.length === 1 && workers[0] === VIEW_RUNTIME_CLIENT,
  `only the view host starts a Worker (${workers.join(', ') || 'none'})`,
);
const runtimeClient =
  all.find(({ file }) => file === VIEW_RUNTIME_CLIENT)?.src ?? '';
assert(
  /VIEW_RUNTIME_URL = '\/view-runtime\.js'/.test(runtimeClient) &&
    (runtimeClient.match(/new\s+Worker\s*\(/g) ?? []).length === 1 &&
    /new\s+Worker\(VIEW_RUNTIME_URL\)/.test(runtimeClient),
  'the one Worker it starts is the view runtime at /view-runtime.js',
);
assert(
  !all.some(({ src }) => /navigator\.serviceWorker|new\s+SharedWorker/.test(src)),
  'no file registers a service worker or a shared worker',
);

// A preview must never be written straight into the host document again.
assert(
  !/dangerouslySetInnerHTML[\s\S]{0,400}sheets\[active\]/.test(src),
  'the spreadsheet preview does not use dangerouslySetInnerHTML',
);

if (failures > 0) {
  console.error(`\n${failures} preview-sandbox assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll preview-sandbox smoke tests passed.');
