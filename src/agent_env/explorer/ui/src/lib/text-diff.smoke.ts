/**
 * Smoke test for the line diff that the view host's `diff` primitive and the Files view's comparison draw.
 *
 * Runner: npm run test:smoke
 */
import { MAX_DIFF_CELLS, diffLines, diffStats } from './text-diff';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const show = (before: string, after: string) =>
  diffLines(before, after)
    .lines.map(l => `${l.op === 'same' ? ' ' : l.op === 'add' ? '+' : '-'}${l.text}`)
    .join('\n');

assert(show('a\nb\nc', 'a\nb\nc') === ' a\n b\n c', 'equal texts are all unchanged lines');
assert(show('a\nb\nc', 'a\nc') === ' a\n-b\n c', 'a removed line');
assert(show('a\nc', 'a\nb\nc') === ' a\n+b\n c', 'an added line');
assert(show('a\nb\nc', 'a\nB\nc') === ' a\n-b\n+B\n c', 'a changed line is a removal then an addition');
assert(show('', 'x') === '-\n+x', 'from empty text');
assert(show('x\n', 'x\n') === ' x\n ', 'a trailing newline is its own empty line, unchanged');
assert(show('a\r\nb', 'a\nb') === ' a\n b', 'Windows line ends compare equal to Unix ones');

const report = diffLines(
  '# Draft report\n\nRevenue grew 4%.\nRisks are low.\n',
  '# Draft report\n\nRevenue grew 6%.\nRisks are low.\nNew: a hiring plan.\n',
);
const stats = diffStats(report);
assert(stats.added === 2 && stats.removed === 1, `counts what changed (+${stats.added} -${stats.removed})`);
assert(report.lines[0]?.before === 1 && report.lines[0]?.after === 1, 'unchanged lines carry both line numbers');
const removed = report.lines.find(l => l.op === 'remove');
assert(removed?.before === 3 && removed.after === undefined, 'a removed line carries only its old number');

// A large text that changed in one place stays exact: the common start and end are set aside first.
const big = Array.from({ length: 5000 }, (_, i) => `line ${i}`).join('\n');
const oneChange = diffLines(big, big.replace('line 2500', 'line two thousand five hundred'));
assert(!oneChange.coarse && diffStats(oneChange).added === 1, 'one change in a large text is diffed exactly');

// Large inputs that differ throughout fall back to a cheap comparison instead of hanging the page.
const everywhere = big
  .replace('line 0\n', 'first\n')
  .replace('line 2500', 'middle')
  .replace('line 4999', 'last');
const t0 = Date.now();
const coarse = diffLines(big, everywhere);
const took = Date.now() - t0;
assert(took < 2000, `a 5000 by 5000 line diff finishes quickly (${took} ms)`);
assert(coarse.coarse && 5000 * 5000 > MAX_DIFF_CELLS, 'and says it compared line by line in place');
const coarseStats = diffStats(coarse);
assert(
  coarseStats.added === 3 && coarseStats.removed === 3,
  `a coarse diff still finds the lines changed in place (+${coarseStats.added} -${coarseStats.removed})`,
);

if (failures > 0) {
  console.error(`\n${failures} text-diff assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll text-diff smoke tests passed.');
