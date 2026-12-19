/**
 * Smoke test for what a click on a view's submit button records and for the summary the host draws before the click.
 *
 * Runner: npm run test:smoke
 */
import { composeDecision, decisionSummary, scriptValues, submitVerdicts } from './view-decision';
import { validateTree } from './view-schema';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const fromScript = scriptValues({ ranking: ['Plan B', 'Plan A'], risk: 'from-script' });
assert(fromScript.problem === null, 'a plain object of named values is taken');
const draft = composeDecision(
  'approve',
  { risk: 'high', comment: 'Ship it.', score: 4 },
  fromScript.values,
  { 'report.md': '# Edited' },
);
assert(draft.verdict === 'approve' && draft.comment === 'Ship it.', 'the verdict and the comment');
assert(!('comment' in draft.values), 'the comment is not also a value');
assert(draft.values.risk === 'from-script', "the script's value wins over a host field of the same name");
assert(JSON.stringify(draft.values.ranking) === '["Plan B","Plan A"]' && draft.values.score === 4, 'every value is kept');
assert(draft.edits['report.md'] === '# Edited', 'the edits');

const summary = decisionSummary(draft, ['approve', 'revise', 'reject']);
const labels = summary.map(l => l.label);
assert(labels.includes('value ranking') && labels.includes('value risk') && labels.includes('value score'), 'the summary lists every value, the script\'s included');
assert(summary.find(l => l.label === 'value ranking')?.value === '["Plan B","Plan A"]', 'with what it records');
assert(summary[0]?.value === 'approve or revise or reject', 'and the verdict choices');
assert(labels.includes('edit report.md'), 'and each edited file');

assert(scriptValues([1, 2]).problem !== null, 'a list is not values');
assert(scriptValues({ 'bad name!': 1 }).problem !== null, 'a value name that is not a field name is refused');

const tree = validateTree(
  {
    type: 'stack',
    children: [
      { type: 'button', label: 'Approve', submit: 'approve' },
      { type: 'table', columns: ['x'], rows: [[{ type: 'button', label: 'No', submit: 'reject' }]] },
      { type: 'button', label: 'Approve again', submit: 'approve' },
    ],
  },
  { inputs: new Set(), scope: new Set(), verdicts: ['approve', 'reject'] },
);
assert(submitVerdicts(tree).join(',') === 'approve,reject', 'the verdicts the drawn buttons record, once each');

if (failures > 0) {
  console.error(`\n${failures} view-decision assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll view-decision smoke tests passed.');
