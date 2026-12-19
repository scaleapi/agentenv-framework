/**
 * Smoke test for the view host's tree validator: every tree a view's script returns is checked against the closed
 * primitive set before anything is drawn, and each hostile tree is refused with a reason.
 *
 * Runner: npm run test:smoke
 */
import {
  MAX_DEPTH,
  MAX_NODES,
  ViewTreeError,
  parseViewDocument,
  validateTree,
  type TreeContext,
  type ValidNode,
} from './view-schema';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const review: TreeContext = {
  inputs: new Set(['report', 'data']),
  scope: new Set(['report.md', 'data.csv', 'reviewer_overview.html']),
  verdicts: ['approve', 'revise', 'reject'],
};
const object: TreeContext = { ...review, verdicts: null };

function refused(node: unknown, ctx: TreeContext = review): string | null {
  try {
    validateTree(node, ctx);
    return null;
  } catch (e) {
    return e instanceof ViewTreeError ? e.message : `threw ${String(e)}`;
  }
}

const C = 'http://127.0.0.1:8291/?a=tree:';
const series = Array(10_000).fill(1);
const points = Array(10_000).fill([0, 1]);
for (const node of [
  { type: 'badge', value: 'Ready', tone: 'muted' },
  { type: 'metric', value: '91%', label: 'Score', tone: 'good' },
  { type: 'slider', name: 'frame', min: 0, max: 2, step: 0.5, on: 'scrub' },
  { type: 'chart', values: series, index: 2 },
  { type: 'map_plot', points },
  { type: 'map_plot', points: [[1, 2], { x: -3, y: 4 }, { x: 0, y: 1.2, label: 'A' }] },
  { type: 'chart', input: 'data' },
  { type: 'map_plot', input: 'data' },
]) assert(refused(node) === null, `a valid ${node.type} is accepted`);

const hostile: [string, unknown, string][] = [
  ['a nonfinite key', { type: 'badge', key: NaN }, 'badge.key'],
  ['a badge link', { type: 'badge', href: C }, 'badge has no property'],
  ['a metric style', { type: 'metric', style: 'color:red' }, 'metric has no property'],
  ['an unknown tone', { type: 'metric', tone: 'red' }, 'metric.tone'],
  ['an infinite slider step', { type: 'slider', step: Infinity }, 'slider.step'],
  ['a slider handler', { type: 'slider', onChange: 'change' }, 'slider has no property'],
  ['an undeclared series', { type: 'chart', input: C }, 'names no declared input'],
  ['a nonfinite series', { type: 'chart', values: [NaN] }, 'chart.values'],
  ['markup in a series', { type: 'chart', values: ['<script>'] }, 'chart.values'],
  ['an oversized series', { type: 'chart', values: [...series, 0] }, 'chart.values'],
  ['an oversized plot', { type: 'map_plot', points: [...points, [0, 0]] }, 'map_plot.points'],
  ['a triple', { type: 'map_plot', points: [[0, 1, 2]] }, 'map_plot.points'],
  ['an infinite coordinate', { type: 'map_plot', points: [[0, -Infinity]] }, 'map_plot.points'],
  ['a missing coordinate', { type: 'map_plot', points: [{ x: 0 }] }, 'map_plot.points'],
  ['a link on a point', { type: 'map_plot', points: [{ x: 1, y: 2, href: C }] }, 'map_plot.points'],
  ['a URL label', { type: 'map_plot', points: [{ x: 1, y: 2, label: C }] }, 'map_plot.points'],
  ['a host label', { type: 'map_plot', points: [{ x: 1, y: 2, label: ' //example.test' }] }, 'map_plot.points'],
  ['an HTML label', { type: 'map_plot', points: [{ x: 1, y: 2, label: '<script>' }] }, 'map_plot.points'],
  ['a nontext label', { type: 'map_plot', points: [{ x: 1, y: 2, label: {} }] }, 'map_plot.points'],
  ['an unknown primitive', { type: 'script', value: "fetch('x')" }, 'unknown primitive "script"'],
  ['a raw HTML primitive', { type: 'iframe', src: C }, 'unknown primitive "iframe"'],
  ['a style property', { type: 'box', style: `background:url(${C}css)` }, 'box has no property "style"'],
  ['a class property', { type: 'text', className: 'x' }, 'text has no property "className"'],
  ['a src property', { type: 'text', value: 'x', src: `${C}src` }, 'text has no property "src"'],
  ['an event handler property', { type: 'button', label: 'x', onClick: 'alert(1)' }, 'button has no property "onClick"'],
  ['a file ref to another host', { type: 'file', ref: `${C}file` }, 'file.ref'],
  ['a protocol-relative ref', { type: 'file', ref: '//127.0.0.1:8291/x' }, 'file.ref'],
  ['an html ref out of scope', { type: 'html', ref: '../../etc/passwd' }, 'html.ref'],
  ['an html ref to a file not in scope', { type: 'html', ref: 'secret.html' }, "not in this view's scope"],
  ['an editor ref out of scope', { type: 'editor', name: 'e', ref: 'other.md' }, "not in this view's scope"],
  ['an open ref out of scope', { type: 'button', label: 'x', open: 'other.md' }, "not in this view's scope"],
  ['files refs out of scope', { type: 'files', refs: ['report.md', 'x.md'] }, "not in this view's scope"],
  ['an undeclared input', { type: 'table', input: 'secrets' }, 'names no declared input'],
  ['a password field', { type: 'input', name: 'p', kind: 'password' }, 'input.kind'],
  ['a verdict the review does not offer', { type: 'button', label: 'Ship', submit: 'ship' }, 'is not a verdict of this review'],
  ['two actions on one button', { type: 'button', label: 'x', on: 'a', open: 'report.md' }, 'at most one of on, submit and open'],
  ['a nested hostile node', { type: 'stack', children: [{ type: 'text', on: 'x' }] }, 'text has no property "on"'],
  ['a hostile node in a table cell', { type: 'table', columns: ['a'], rows: [[{ type: 'img', src: C }]] }, 'unknown primitive "img"'],
  ['a root that is not a node', 'just text', 'a node must be an object'],
  ['a number where a number belongs not', { type: 'meter', value: 'NaN' }, 'meter.value'],
  ['an infinite number', { type: 'meter', value: Infinity }, 'meter.value'],
  ['a gap outside the tokens', { type: 'stack', gap: 7 }, 'stack.gap'],
  ['a __proto__ property', JSON.parse('{"type":"text","__proto__":{"x":1}}'), 'text has no property "__proto__"'],
];
for (const [label, node, expected] of hostile) {
  const why = refused(node);
  assert(why !== null && why.includes(expected), `${label} is refused (${why})`);
}

assert(
  refused({ type: 'button', label: 'Approve', submit: 'approve' }, object) === null,
  'a submit button in an object view is drawn (the host gives it nothing to record)',
);

const wide = {
  type: 'stack',
  children: Array.from({ length: MAX_NODES }, (_, i) => ({ type: 'text', value: String(i) })),
};
assert(refused(wide)?.includes('nodes') ?? false, `a tree over ${MAX_NODES} nodes is refused`);
let deep: unknown = { type: 'text' };
for (let i = 0; i <= MAX_DEPTH; i++) deep = { type: 'box', children: [deep] };
assert(refused(deep)?.includes('deeper') ?? false, `a tree deeper than ${MAX_DEPTH} is refused`);
assert(refused({ type: 'text', value: 'x'.repeat(300_000) })?.includes('text.value') ?? false, 'a huge string is refused');

// What is accepted is normalized: strings become text, text children join, unknown nothing survives.
const ok = validateTree(
  {
    type: 'stack',
    key: 'root',
    children: [
      'loose string',
      7,
      { type: 'text', children: ['a', 'b', 3] },
      { type: 'markdown', value: `![leak](${C}md-image) [link](javascript:alert(1))` },
      { type: 'table', columns: ['n'], rows: [['<img src=x onerror=alert(1)>'], [{ type: 'meter', value: 1, max: 2 }]] },
      { type: 'files' },
      { type: 'button', label: 'Approve', submit: 'approve' },
    ],
  },
  review,
);
const kids = ok.children;
assert(ok.key === 'root', 'a key survives');
assert(kids[0]?.type === 'text' && kids[0]?.props.value === 'loose string', 'a string child becomes text');
assert(kids[1]?.type === 'text' && kids[1]?.props.value === '7', 'a number child becomes text');
assert(kids[2]?.props.value === 'ab3', "text's children join into its value");
assert(kids[3]?.type === 'markdown', 'markdown with an image and a javascript: link is accepted (drawn as text)');
const cell = kids[4]?.rows?.[1]?.[0] as ValidNode | undefined;
assert(kids[4]?.rows?.[0]?.[0] === '<img src=x onerror=alert(1)>', 'an HTML-looking cell stays a string');
assert(cell?.type === 'meter', 'a node in a table cell is validated and kept');
assert(kids[5]?.type === 'files' && kids[5]?.props.refs === undefined, 'files with no refs means every file in scope');

// The document itself.
const doc = parseViewDocument({
  format: 'agentenv-view/v1',
  title: 'Accounts',
  inputs: { accounts: { ref: 'crm/accounts.jsonl', as: 'jsonl', limit: 500 } },
  script: 'function view() { return h("text", { value: "hi" }); }',
});
assert(doc.ok && doc.document.inputs.accounts?.as === 'jsonl', 'a scripted document parses');
for (const [label, bad] of [
  ['an unknown format', { format: 'agentenv-view/v2', title: 'x', ui: { type: 'text' } }],
  ['neither ui nor script', { format: 'agentenv-view/v1', title: 'x' }],
  ['both ui and script', { format: 'agentenv-view/v1', title: 'x', ui: { type: 'text' }, script: 's' }],
  ['an unknown key', { format: 'agentenv-view/v1', title: 'x', ui: { type: 'text' }, scope: ['../x'] }],
  ['an input ref that is an address', { format: 'agentenv-view/v1', title: 'x', ui: { type: 'text' }, inputs: { a: { ref: 'https://x/y', as: 'text' } } }],
] as const) {
  assert(!parseViewDocument(bad).ok, `a document with ${label} is refused`);
}

if (failures > 0) {
  console.error(`\n${failures} view-schema assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll view-schema smoke tests passed.');
