import { strict as assert } from 'node:assert';
import type { Page } from 'playwright';
import * as canaries from './canaries';

/** Supply the document at the API boundary so even trees rejected by storage reach the browser validator. */
export async function checkPrimitives(page: Page, base: string) {
  const mark = canaries.mark();
  const canary = `http://127.0.0.1:${canaries.PORTS.canary}/?a=tree:primitives`;
  const literal = `<script src="${canary}"></script>`;
  const series = [2, 5, 1];
  const points = [[1, 2], { x: 3, y: 4, label: 'Station B' }];
  const slider = { type: 'slider', name: 'frame', label: 'Frame', min: 0, max: 2, step: 1, on: 'scrub' };
  let document: Record<string, unknown>;
  await page.route('**/api/v1/artifacts/plot-demo', route => route.fulfill({ json: {
    id: 'plot-demo', version: 1, view: 'plots',
    files: ['series', 'points'].map(filename => ({ filename, object_url: filename })),
  } }));
  await page.route('**/api/v1/views/plots', route => route.fulfill({ json: { id: 'plots', version: 1, document } }));
  await page.route('**/api/v1/objects/content?*', route => route.fulfill({
    json: new URL(route.request().url()).searchParams.get('object_url') === 'series' ? series : points,
  }));
  await page.route('**/api/v1/me', route => route.fulfill({ json: { id: 'local', groups: [], kind: 'person' } }));
  await page.route('**/api/v1/reviews/plot-demo/score', route => route.fulfill({ json: {
    instance_id: 'plot-demo', step_id: 'score', state: 'awaiting', assigned_reviewers: [], assigned_groups: [],
    view: 'plots', files: [], verdicts: ['approve'], may_decide: true, earlier_decisions: [], earlier_rounds: [],
  } }));
  const open = async (spec: object, state = 'drawn', path = '/universes/plot-demo') => {
    document = { format: 'agentenv-view/v1', title: 'Plot demo', ...spec };
    await page.goto(base + path);
    await page.locator('[data-view-state]:not([data-view-state="loading"])').waitFor({ timeout: 8000 });
    assert.equal(await page.locator('[data-view-host]').getAttribute('data-view-state'), state, JSON.stringify(spec));
  };

  const root = page.locator('[data-view-root]');
  const range = root.getByRole('slider', { name: 'Frame' });
  const chart = root.getByRole('img', { name: 'Trend' });
  const map = root.getByRole('img', { name: 'Positions' });
  await open({ values: { frame: 1 }, ui: { type: 'stack', children: [
    { type: 'badge', tone: 'good', value: literal },
    { type: 'metric', tone: 'muted', label: literal, value: '88%' },
    slider,
    { type: 'chart', title: 'Trend', values: series, index: 1 },
    { type: 'map_plot', title: 'Positions', points },
  ] } });
  assert.equal(await root.locator('[data-primitive="badge"]').textContent(), literal);
  assert.equal(await root.locator('[data-primitive="metric"]').textContent(), literal + '88%');
  assert.equal(await root.locator('script, img, image, a, iframe, [href], [src]').count(), 0);
  assert.equal(await range.inputValue(), '1');
  await range.press('ArrowRight');
  assert.equal(await root.locator('output').textContent(), '2');
  assert.equal(await chart.getAttribute('viewBox'), '0 0 320 180');
  assert.equal(await chart.locator('polyline').count(), 1);
  assert.ok(await chart.locator('line').count() > 0);
  assert.equal(await chart.locator('circle').count(), 3);
  assert.equal(await chart.locator('circle').nth(1).getAttribute('data-selected'), '');
  assert.equal(await map.locator('circle').count(), 2);
  assert.equal(await map.locator('circle').nth(1).locator('title').textContent(), 'Station B');
  const viewBox = () => map.getAttribute('viewBox');
  const initial = await viewBox();
  await root.getByRole('button', { name: 'Zoom in' }).click();
  const zoomed = await viewBox();
  assert.notEqual(zoomed, initial);
  await root.getByRole('button', { name: 'Zoom out' }).click();
  assert.equal(await viewBox(), initial);
  await map.scrollIntoViewIfNeeded();
  const box = await map.boundingBox();
  assert.ok(box);
  await page.mouse.move(box.x + 30, box.y + 30);
  await page.mouse.down();
  await page.mouse.move(box.x + 55, box.y + 40, { steps: 4 });
  await page.mouse.up();
  assert.notEqual(await viewBox(), initial);
  await root.getByRole('button', { name: 'Reset', exact: true }).click();
  assert.equal(await viewBox(), initial);

  await open({
    inputs: { series: { ref: 'series', as: 'json' }, points: { ref: 'points', as: 'json' } },
    script: `
      function init() { return 0; }
      function update(state, event, ctx) {
        return event.name === 'scrub' && event.payload.field === 'frame' ? ctx.values.frame : state;
      }
      function view(index) {
        return h('stack', {}, ${JSON.stringify(slider)},
          h('chart', {title:'Trend', input:'series', index}),
          h('map_plot', {title:'Positions', input:'points', index}));
      }`,
  });
  assert.equal(await chart.locator('circle').count(), 3);
  assert.equal(await map.locator('circle').count(), 2);
  await range.press('ArrowRight');
  await chart.locator('circle:nth-of-type(2)[data-selected]').waitFor({ timeout: 5000 });
  assert.equal(await map.locator('circle').nth(1).getAttribute('data-selected'), '');
  assert.equal(await root.locator('output').textContent(), '1');

  await open({ ui: { type: 'stack', children: [
    { ...slider, min: 1, max: 5, step: 0.5 },
    { type: 'button', label: 'Accept', submit: 'approve' },
  ] } }, 'drawn', '/reviews/plot-demo/score');
  const summary = page.locator('[data-summary-line="value frame"] dd');
  assert.equal(await summary.textContent(), '1');
  await range.press('ArrowRight');
  assert.equal(await summary.textContent(), '1.5');
  assert.equal(await root.locator('output').textContent(), '1.5');
  const submitBtn = root.locator('[data-submit="approve"]');
  assert.equal(await submitBtn.count(), 1);
  assert.ok((await submitBtn.getAttribute('title') ?? '').toLowerCase().includes('records approve'));

  for (const node of [
    { type: 'badge', href: canary },
    { type: 'metric', style: { background: `url(${canary})` } },
    { ...slider, src: canary },
    { type: 'chart', src: canary },
    { type: 'map_plot', points: [{ x: 1, y: 2, href: canary }] },
    { type: 'map_plot', points: [{ x: 1, y: 2, label: literal }] },
    { type: 'map_plot', points: [{ x: 1, y: 2, label: canary }] },
    { type: 'chart', values: [literal] },
  ]) {
    await open({ ui: node }, 'refused');
    assert.equal(await root.count(), 0);
  }
  for (const expression of ['{type:"chart", values:[NaN]}', '{type:"map_plot", points:[[0, Infinity]]}']) {
    await open({ script: `function view() { return ${expression}; }` }, 'refused');
    assert.equal(await root.count(), 0);
  }
  assert.equal(canaries.anythingSince(mark), 0, JSON.stringify(canaries.since(mark)));
}
