import assert from 'node:assert/strict';
import {
  taskSource,
  taskVerifier,
  isInternalTask,
  isInternalUniverse,
  isInternalWorkflow,
  formatUniverseDragPayload,
  displayUniverseName,
  displayTaskName,
  displayReviewName,
} from './display-name';

const id = 'sales-report-20261221t165418z__7b86b2eb66c4bb79';
assert.equal(displayUniverseName({ id }), 'Sales Report');
assert.equal(
  displayUniverseName({ id, metadata: { title: 'Annual sales', label: 'Sales' } }),
  'Annual sales',
);
assert.equal(displayUniverseName({ id, metadata: { lineage: { pr_title: 'Fix totals' } } }), 'Fix totals');
assert.equal(
  displayTaskName({
    id,
    steps: [
      { type: 'prompt_agent', prompt: '  ' },
      { type: 'prompt_agent', prompt: '\n## Check the ledger\nThen report.' },
    ],
  }),
  'Check the ledger',
);
assert.equal(displayTaskName({ id, metadata: { name: 'Review totals' } }), 'Review totals');
assert.equal(
  displayReviewName({ label: null, step_id: 'review_sales', task_id: 'monthly-report' }),
  'Review Sales · Monthly Report',
);

for (const item of [
  { metadata: { role: 'latent' } },
  { metadata: { role: 'task_visible' } },
  { metadata: { role: 'task_output' } },
  { type: 'view' },
  { metadata: { role: 'view' } },
  { id: 'launch-payload-abc' },
  { id: 'report-payload-170840' },
  { id: 'data-latent' },
  { id: 'run-case-visible' },
  { id: 'view-1' },
  { id: 'run__123' },
  { id: 'taskgen-stage-a' },
])
  assert.ok(isInternalUniverse(item));
assert.ok(!isInternalUniverse({ id: 'dataset', metadata: { role: 'visible' } }));
assert.ok(!isInternalUniverse({ id: 'pr-review-dev', metadata: { role: 'seed_universe' } }));
for (const wf of [
  { name: 'review-demo' },
  { name: 'review-demo-open' },
  { name: 'ask-demo' },
  { name: 'custom-fixture', plugin: 'fixtures (dev/demo/bundle)' },
  { name: 'flagged', internal: true },
])
  assert.ok(isInternalWorkflow(wf));
assert.ok(!isInternalWorkflow({ name: 'pr-review-counterfactual-taskgen', plugin: 'agentenv-pr-review' }));
for (const name of [
  'read-greeting',
  'sleepy',
  'slow',
  'demo-draft',
  'demo-publish',
  'demo-ask',
  'pipeline-stage-check',
  'runner-conformance-ready',
  'pause-test',
  'retry-test',
  'kill-test',
])
  assert.ok(isInternalTask({ id: name }));
assert.ok(isInternalTask({ steps: [{ type: 'taskgen_check' }] }));
assert.ok(!isInternalTask({ steps: [{ type: 'taskgen_check' }, { type: 'prompt_agent' }] }));
const payload = formatUniverseDragPayload(
  { id: 'one/two', type: 'file_artifact_universe', version: 3, metadata: { title: '<One> & two' } },
  'https://example.org',
);
assert.equal(payload.uri, 'https://example.org/universes/one%2Ftwo?version=3');
assert.equal(
  payload.text,
  'Universe one/two v3 (file_artifact_universe)\nhttps://example.org/universes/one%2Ftwo?version=3',
);
assert.equal(
  payload.html,
  '<a href="https://example.org/universes/one%2Ftwo?version=3">&lt;One&gt; &amp; two (one/two v3)</a>',
);
const task = {
  steps: [
    { type: 'load_artifact', artifact_id: 'first', artifact_version: 4 },
    { type: 'rubrics_verifier', criteria: [{}, {}] },
  ],
};
assert.deepEqual(taskSource(task), { id: 'first', version: 4 });
assert.deepEqual(taskSource({ ...task, metadata: { source_universe: { id: 'original', version: 1 } } }), {
  id: 'original',
  version: 1,
});
assert.equal(taskVerifier(task), 'Rubrics · 2 criteria');
