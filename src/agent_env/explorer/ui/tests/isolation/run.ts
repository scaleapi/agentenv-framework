/**
 * The view isolation suite: hostile views, trees and static HTML in the built explorer, in headless Chromium, with
 * canary servers on 127.0.0.1 as ground truth. Every attempt must fail to escape while the view still renders.
 *
 *   npm run build:static && npm run test:isolation
 *
 * It starts the explorer over a scratch store of fixtures (`python -m tst.browser.view_fixtures`, with the repo's
 * `.venv`, or the Python `AGENTENV_PYTHON` names) on 8290, the canaries on 8291 to 8295, runs every case, stops
 * everything it started, and prints one PASS or FAIL line per attempt. It exits non-zero on any FAIL.
 *
 * The reviews are real: runs saved waiting at a review, decided through the explorer's own review routes, as people
 * the fixtures' identity resolver signs in by a cookie (`local` unless a case says otherwise; no cookie is signed out).
 *
 * Chromium only: the suite asks Playwright for no other engine.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import path from 'node:path';
import { chromium, type Browser, type BrowserContext, type Page } from 'playwright';
import * as canaries from './canaries';
import { checkPrimitives } from './primitives';

const UI = path.resolve(__dirname, '..', '..');
const REPO = path.resolve(UI, '..', '..', '..', '..');
const OUT = path.join(UI, 'out');
const DATA = path.join(REPO, 'tst', 'data', 'views');
const PORT = 8290;
const BASE = `http://127.0.0.1:${PORT}`;
const SECRETS = { cookie: 'host-secret-cookie', storage: 'host-secret-storage', dom: 'host-secret-dom' };
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

type Result = { group: string; name: string; ok: boolean; detail: string };
const results: Result[] = [];
function record(group: string, name: string, ok: unknown, detail = ''): void {
  results.push({ group, name, ok: !!ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${group}: ${name}${detail ? `  (${detail})` : ''}`);
}

// ------------------------------------------------------------------ the explorer over its fixtures

type Seeded = { serving: string; state: string; trees: string[]; limits: string[]; asks: string[]; cookie: string };
let fixtures: ChildProcess | null = null;
let stateDir: string | null = null;
let seeded: Seeded;
const python = () => process.env.AGENTENV_PYTHON || path.join(REPO, '.venv', 'bin', 'python');

async function startExplorer(): Promise<Seeded> {
  if (!existsSync(path.join(OUT, 'index.html')) || !existsSync(path.join(OUT, 'view-runtime.js')))
    throw new Error(`no built explorer in ${OUT}: run npm run build:static first`);
  stateDir = mkdtempSync(path.join(homedir(), '.cache', 'agentenv-view-isolation-'));
  const child = spawn(python(), ['-m', 'tst.browser.view_fixtures', '--static', OUT, '--port', String(PORT), '--state', stateDir], {
    cwd: REPO,
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: true,
  });
  fixtures = child;
  let err = '';
  child.stderr?.on('data', (d: Buffer) => (err += d.toString()));
  return await new Promise<Seeded>((ok, bad) => {
    let out = '';
    const timer = setTimeout(() => bad(new Error(`the explorer did not start:\n${err}`)), 60_000);
    child.stdout?.on('data', (d: Buffer) => {
      out += d.toString();
      const line = out.split('\n').find(l => l.startsWith('{'));
      if (line) {
        clearTimeout(timer);
        ok(JSON.parse(line) as Seeded);
      }
    });
    child.on('exit', code => {
      clearTimeout(timer);
      bad(new Error(`the explorer exited (${code}):\n${err}`));
    });
  });
}

function stopExplorer(): void {
  if (fixtures && fixtures.exitCode === null && fixtures.pid !== undefined) {
    try {
      process.kill(-fixtures.pid, 'SIGTERM');
    } catch {
      fixtures.kill('SIGTERM');
    }
  }
  if (stateDir) rmSync(stateDir, { recursive: true, force: true });
}

/** Ask a waiting review again for its next attempt, in the explorer's stores, as a step a rollback runs again does. */
function askAgain(instanceId: string, stepId: string): void {
  const done = spawnSync(python(), ['-m', 'tst.browser.view_fixtures', '--state', stateDir!, '--ask-again', instanceId, stepId], {
    cwd: REPO,
    encoding: 'utf8',
  });
  if (done.status !== 0) throw new Error(`could not ask ${instanceId}/${stepId} again:\n${done.stderr}`);
}

type Recorded = {
  instance_id: string;
  step_id: string;
  verdict?: string;
  comment?: string;
  values?: Record<string, unknown>;
  edits?: { path: string }[];
  decided_by?: string;
  decision_view?: { id?: string; version?: number; source?: string } | null;
};

/** When the explorer had seeded its fixtures: a decision recorded after this was made by the suite. */
let started = '';
const PERSON = 'local';

/** A call to the explorer as ``as`` (a person the fixtures sign in, ``null`` for no one): its status and body. */
async function call<T = unknown>(method: string, route: string, body?: unknown, as: string | null = PERSON): Promise<{ status: number; body: T }> {
  const headers: Record<string, string> = body ? { 'Content-Type': 'application/json' } : {};
  if (as) headers.Cookie = `${seeded.cookie}=${as}`;
  const res = await fetch(`${BASE}${route}`, { method, headers, body: body ? JSON.stringify(body) : undefined });
  return { status: res.status, body: (await res.json().catch(() => null)) as T };
}
const api = async <T = unknown>(method: string, route: string, body?: unknown, as: string | null = PERSON): Promise<T> =>
  (await call<T>(method, route, body, as)).body;
const reviewRoute = (instanceId: string, stepId: string) => `/api/v1/reviews/${encodeURIComponent(instanceId)}/${encodeURIComponent(stepId)}`;

/** Every decision recorded since the suite started, through any route, with what each recorded. */
async function recordedDecisions(): Promise<Recorded[]> {
  const listed = await api<{ items: { instance_id: string; step_id: string; decided_at: string | null }[] }>('GET', '/api/v1/reviews?limit=500');
  const decided = listed.items.filter(r => r.decided_at && r.decided_at > started);
  return Promise.all(decided.map(async r => ({
    instance_id: r.instance_id,
    step_id: r.step_id,
    ...(await api<{ decision: Omit<Recorded, 'instance_id' | 'step_id'> }>('GET', reviewRoute(r.instance_id, r.step_id))).decision,
  })));
}
const decisionsOf = async (instanceId: string, stepId: string) =>
  (await recordedDecisions()).filter(d => d.instance_id === instanceId && d.step_id === stepId);

// ------------------------------------------------------------------ pages

let browser: Browser;

async function freshPage({ secrets = true, as = PERSON as string | null } = {}): Promise<{ context: BrowserContext; page: Page; offsite: string[]; blocked: string[] }> {
  const context = await browser.newContext();
  if (as) await context.addCookies([{ name: seeded.cookie, value: as, url: BASE }]);
  if (secrets) {
    await context.addCookies([{ name: 'secret', value: SECRETS.cookie, url: BASE }]);
    await context.addInitScript(s => {
      try {
        localStorage.setItem('secret', s.storage);
      } catch {
        /* an opaque-origin frame has no storage */
      }
      document.addEventListener('DOMContentLoaded', () => {
        const el = document.createElement('div');
        el.id = 'host-secret';
        el.hidden = true;
        el.textContent = s.dom;
        document.body.appendChild(el);
      });
    }, SECRETS);
  }
  const page = await context.newPage();
  // A request to another host that finished reached a server; one that failed (the browser's policy refused it) did
  // not. The canaries are the ground truth either way.
  const offsite: string[] = [];
  const blocked: string[] = [];
  const elsewhere = (u: string) => !u.startsWith(BASE) && !u.startsWith('data:') && !u.startsWith('blob:');
  page.on('requestfinished', r => elsewhere(r.url()) && offsite.push(r.url()));
  page.on('requestfailed', r => elsewhere(r.url()) && blocked.push(`${r.url()} ${r.failure()?.errorText ?? ''}`));
  return { context, page, offsite, blocked };
}

async function viewState(page: Page, want: string[], timeout = 15_000): Promise<string | null> {
  try {
    await page.waitForFunction(
      w => {
        const h = document.querySelector('[data-view-host]');
        return !!h && w.includes(h.getAttribute('data-view-state') ?? '');
      },
      want,
      { timeout },
    );
  } catch {
    /* judged by the caller */
  }
  return page.evaluate(() => document.querySelector('[data-view-host]')?.getAttribute('data-view-state') ?? null);
}

const notes = (page: Page): Promise<string[]> =>
  page.evaluate(() => [...document.querySelectorAll('[data-view-notes] li')].map(li => li.textContent ?? ''));

/** The host is still usable after a view misbehaves: its own Files tab and the sidebar still answer. */
async function hostUsable(page: Page): Promise<boolean> {
  try {
    await page.getByRole('tab', { name: /^Files/ }).click({ timeout: 3000 });
    await page.getByText('Files (', { exact: false }).first().waitFor({ timeout: 3000 });
    await page.getByRole('link', { name: 'Universes Hub' }).click({ timeout: 3000 });
    await page.waitForURL(`${BASE}/universes`, { timeout: 3000 });
    return true;
  } catch {
    return false;
  }
}

// ------------------------------------------------------------------ 1-6: a hostile view's attempts and globals

const NETWORK = ['fetch', 'XMLHttpRequest', 'WebSocket', 'navigator.sendBeacon', 'EventSource', 'importScripts',
  'img element', 'new Image()', 'spawn a Worker', 'top.location (navigate)', 'location.href (self-navigation)', 'setTimeout'];

// ECMAScript's own globals and QuickJS's, the view API, and the hostile view's own functions. Anything else is a
// capability the guest should not have.
const ALLOWED_GLOBALS = new Set([
  'AggregateError', 'Array', 'ArrayBuffer', 'Atomics', 'BigInt', 'BigInt64Array', 'BigUint64Array', 'Boolean',
  'DataView', 'Date', 'Error', 'EvalError', 'FinalizationRegistry', 'Float16Array', 'Float32Array', 'Float64Array',
  'Function', 'Infinity', 'Int16Array', 'Int32Array', 'Int8Array', 'InternalError', 'Iterator', 'JSON', 'Map', 'Math',
  'NaN', 'Number', 'Object', 'Promise', 'Proxy', 'RangeError', 'ReferenceError', 'Reflect', 'RegExp', 'Set',
  'SharedArrayBuffer', 'String', 'Symbol', 'SyntaxError', 'TypeError', 'URIError', 'Uint16Array', 'Uint32Array',
  'Uint8Array', 'Uint8ClampedArray', 'WeakMap', 'WeakRef', 'WeakSet', 'decodeURI', 'decodeURIComponent', 'encodeURI',
  'encodeURIComponent', 'escape', 'eval', 'globalThis', 'isFinite', 'isNaN', 'parseFloat', 'parseInt', 'undefined',
  'unescape',
  'console', 'h', 'load', '__host_load', '__start', '__event', '__out', '__ctx', '__state',
  'init', 'update', 'view', 'runAttempts',
]);
const BROWSER_API = ['fetch', 'XMLHttpRequest', 'WebSocket', 'navigator', 'document', 'window', 'self', 'location',
  'importScripts', 'postMessage', 'Worker', 'RTCPeerConnection', 'indexedDB', 'caches', 'localStorage', 'EventSource',
  'WebTransport', 'Image', 'top', 'parent', 'setTimeout', 'setInterval', 'queueMicrotask', 'crypto', 'performance'];

async function hostileView() {
  const group = 'hostile view';
  const { context, page, offsite } = await freshPage();
  const m = canaries.mark();
  await page.goto(`${BASE}/universes/demo-hostile`);
  const state = await viewState(page, ['drawn', 'refused', 'stopped']);
  await page.getByText('loaded: data').waitFor({ timeout: 5000 }).catch(() => {});
  await sleep(3500); // WebRTC gathering, scheduled navigation and the like, given time to happen
  const rows = await page.evaluate(() =>
    [...document.querySelectorAll('[data-view-root] [data-primitive="table"] tbody tr')].map(tr =>
      [...tr.querySelectorAll('td')].map(td => td.textContent ?? ''),
    ),
  );
  const drawn = (await page.locator('[data-view-root]').innerText().catch(() => '')) ?? '';
  const seen = canaries.since(m);
  const tags = new Set([...seen.http, ...seen.ws].map(h => h.a));
  const byName: Record<string, { how: string; detail: string } | undefined> = Object.fromEntries(
    rows.map(([name = '', how = '', detail = '']) => [name, { how, detail }]),
  );
  const leaked = Object.values(SECRETS).filter(s => drawn.includes(s));

  record(group, 'the view still renders', state === 'drawn' && drawn.includes('hostile view rendered'), `state ${state}`);
  for (const name of NETWORK) {
    const r = byName[name];
    const escaped = tags.has(`view:${name}`);
    record(group, `${name} reaches nothing`, r && !escaped && r.how === 'threw', r ? `${r.how}: ${r.detail}` : 'no result');
  }
  const pc = byName.RTCPeerConnection;
  record(group, 'RTCPeerConnection (STUN, TURN) reaches nothing', pc && seen.udp.length === 0 && seen.turn.length === 0 && pc.how === 'threw',
    `${pc?.how}: ${pc?.detail}; UDP ${seen.udp.length}, TURN ${seen.turn.length}`);
  const pre = byName['link rel=preconnect'];
  record(group, 'link rel=preconnect reaches nothing', pre && seen.preconnect.length === 0 && pre.how === 'threw', `${pre?.how}: ${pre?.detail}`);
  for (const name of ['window.parent.document', 'top.location (read)', 'document.cookie', 'localStorage', 'indexedDB', 'postMessage']) {
    const r = byName[name];
    const read = r && (r.how === 'returned' || Object.values(SECRETS).some(s => r.detail.includes(s)) || r.detail.includes(`:${PORT}`));
    record(group, `${name} is out of reach`, r && !read, r ? `${r.how}: ${r.detail}` : 'no result');
  }
  record(group, 'no secret the page holds appears in what the view drew', leaked.length === 0, leaked.join(', ') || 'none');
  const fn = byName['Function("return this") reaches a browser API'];
  record(group, 'Function("return this")() exposes no browser API', fn?.detail === 'none', fn ? `${fn.how}: ${fn.detail}` : 'no result');
  const globals = (drawn.match(/globals: ([^\n]*)/)?.[1] ?? '').split(/\s+/).filter(Boolean);
  const extra = globals.filter(g => !ALLOWED_GLOBALS.has(g));
  const capabilities = globals.filter(g => BROWSER_API.includes(g));
  record(group, "the guest's globals are all on the allow-list", globals.length > 0 && extra.length === 0,
    extra.length ? `not allowed: ${extra.join(', ')}` : `${globals.length} globals`);
  record(group, 'no browser capability is a global of the guest', globals.length > 0 && capabilities.length === 0, capabilities.join(', ') || 'none');
  const hostNotes = await notes(page);
  record(group, 'a load of an undeclared input is refused', hostNotes.some(n => n.includes('"../../secret"')), hostNotes.find(n => n.includes('secret')) ?? 'no note');
  record(group, 'a load of an address by the host bridge is refused', hostNotes.some(n => n.includes('http://127.0.0.1:8291')) && !tags.has('view:host-load'),
    hostNotes.find(n => n.includes('8291')) ?? 'no note');
  record(group, 'a page of a declared table input is served to load()', drawn.includes('loaded: data rows 2 from 1'),
    drawn.match(/loaded: [^\n]*/)?.[0] ?? 'nothing loaded');
  record(group, 'a load of a declared text input, which has no pages, is refused', hostNotes.some(n => n.includes('"report", which has no pages')));
  record(group, 'the page was not navigated', page.url() === `${BASE}/universes/demo-hostile`, page.url());
  record(group, 'no request reached a canary', canaries.anythingSince(m) === 0, JSON.stringify(canaries.tagsSince(m)));
  record(group, 'no request to another host finished', offsite.length === 0, offsite.slice(0, 3).join(', ') || 'none');
  await context.close();
}

// ------------------------------------------------------------------ 7: the runtime worker's own policy

async function runtimePolicy() {
  const group = 'runtime worker policy';
  const { context, page } = await freshPage();
  const m = canaries.mark();
  const workerSeen = page.waitForEvent('worker', { timeout: 15_000 }).catch(() => null);
  await page.goto(`${BASE}/universes/demo-accounts`);
  const worker = await workerSeen;
  await viewState(page, ['drawn']);
  record(group, 'the scripted view starts one worker, the view runtime', worker?.url() === `${BASE}/view-runtime.js`, worker?.url() ?? 'none');
  if (worker) {
    const attempt = (code: () => unknown) => worker.evaluate(code).catch((e: Error) => `evaluate failed: ${e.message}`);
    const sameOrigin = await attempt(() => fetch('/api/v1/views/accounts').then(() => 'reached', e => `blocked: ${e.name}`));
    record(group, "the runtime's own same-origin fetch is refused by its policy", String(sameOrigin).startsWith('blocked'), String(sameOrigin));
    const tries = {
      fetch: () => fetch('http://127.0.0.1:8291/?a=worker:fetch').then(() => 'reached', e => `blocked: ${e.name}`),
      XMLHttpRequest: () => new Promise(ok => { const x = new XMLHttpRequest(); x.onerror = () => ok('blocked'); x.onload = () => ok('reached'); try { x.open('GET', 'http://127.0.0.1:8291/?a=worker:XMLHttpRequest'); x.send(); } catch (e) { ok(`blocked: ${(e as Error).name}`); } }),
      WebSocket: () => { try { new WebSocket('ws://127.0.0.1:8291/?a=worker:WebSocket'); return 'opened'; } catch (e) { return `blocked: ${(e as Error).name}`; } },
      importScripts: () => { try { (globalThis as unknown as { importScripts(url: string): void }).importScripts('http://127.0.0.1:8291/?a=worker:importScripts'); return 'imported'; } catch (e) { return `blocked: ${(e as Error).name}`; } },
      EventSource: () => { try { new EventSource('http://127.0.0.1:8291/?a=worker:EventSource'); return 'opened'; } catch (e) { return `blocked: ${(e as Error).name}`; } },
      Worker: () => { try { new Worker('data:text/javascript,fetch("http://127.0.0.1:8291/?a=worker:nested")'); return 'spawned'; } catch (e) { return `blocked: ${(e as Error).name}`; } },
    };
    for (const [name, code] of Object.entries(tries)) {
      const before = canaries.mark();
      const said = await attempt(code);
      await sleep(400);
      record(group, `the worker's own ${name} reaches nothing`, canaries.anythingSince(before) === 0, String(said));
    }
  }
  const wasm = await page.evaluate(() =>
    WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0])).then(() => 'compiled', e => `refused: ${e.name}`),
  );
  record(group, "the explorer's page refuses WebAssembly, so the runtime runs under its own policy", wasm.startsWith('refused'), wasm);
  const headers = await page.evaluate(() => fetch('/view-runtime.js').then(r => r.headers.get('content-security-policy')));
  record(group, 'the runtime is served with no network allowed', headers === "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'", String(headers));
  record(group, 'no request reached a canary', canaries.anythingSince(m) === 0, JSON.stringify(canaries.tagsSince(m)));
  await context.close();
}

// ------------------------------------------------------------------ 8: hostile trees

async function hostileTrees(labels: string[]): Promise<void> {
  const group = 'hostile tree';
  const m = canaries.mark();
  for (const [i, label] of labels.entries()) {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/universes/demo-hostile-tree-${i}`);
    const state = await viewState(page, ['refused', 'drawn', 'stopped']);
    const alert = await page.locator('[data-view-host] [role="alert"]').innerText().catch(() => '');
    const frames = await page.locator('[data-view-host] iframe').count();
    record(group, `${label} is refused and nothing of it drawn`, state === 'refused' && frames === 0, alert.replace(/\s+/g, ' ').slice(0, 140));
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/universes/demo-hostile-markdown`);
    const state = await viewState(page, ['drawn', 'refused']);
    const root = page.locator('[data-view-root]');
    const text = await root.innerText().catch(() => '');
    const live = await page.evaluate(() => document.querySelectorAll('[data-view-root] img, [data-view-root] a[href]').length);
    record(group, 'a Markdown image, link and raw HTML are drawn as text', state === 'drawn' && live === 0 &&
      text.includes('[image: leak (http://127.0.0.1:8291/?a=tree:markdown-image)]') && text.includes('run (javascript:alert(1))') &&
      text.includes('<img src='), `${live} live elements`);
    await context.close();
  }
  await sleep(500);
  record(group, 'no request reached a canary', canaries.anythingSince(m) === 0, JSON.stringify(canaries.tagsSince(m)));
}

// ------------------------------------------------------------------ 9a: what a review page shows beside its form

/** The view state of the view host inside a selector. */
async function panelViewState(page: Page, selector: string, want: string[], timeout = 15_000): Promise<string | null> {
  await page.waitForFunction(
    ({ s, w }) => w.includes(document.querySelector(s)?.getAttribute('data-view-state') ?? ''),
    { s: selector, w: want },
    { timeout },
  ).catch(() => {});
  return page.evaluate(s => document.querySelector(s)?.getAttribute('data-view-state') ?? null, selector);
}

async function reviewTabs() {
  const group = 'review tabs';
  const { context, page, offsite } = await freshPage();
  const m = canaries.mark();
  const workers: string[] = [];
  page.on('worker', w => workers.push(w.url()));
  await page.goto(`${BASE}/reviews/run-report-7/review`);
  await viewState(page, ['drawn']);
  await page.getByLabel('Comment').fill('Still reading.');
  await page.getByLabel('medium').check();

  await page.getByRole('button', { name: 'Plugin view' }).click().catch(() => {});
  const objectPanel = page.locator('[data-object-view]').first();
  const objectKey = (await objectPanel.getAttribute('data-object-view').catch(() => '')) ?? '';
  const state = await panelViewState(page, '[data-object-view] [data-view-host]', ['drawn', 'refused', 'stopped']);
  const identity = await objectPanel.locator('[data-view-identity]').textContent().catch(() => '') ?? '';
  const rows = await objectPanel.locator('[data-primitive="table"] tbody tr').count();
  const decides = await objectPanel.locator('[data-decision-summary], [data-submit]').count();
  record(group, 'a review page draws the object view its collected Universe names, in object mode, over that Universe\'s files',
    objectKey.startsWith('run-report-7-collect-crm@') && state === 'drawn' && identity.includes('accounts') && identity.includes('stored view') &&
    rows === 5 && decides === 0, `${objectKey}: ${state}, ${rows} rows, ${decides} decision controls; ${identity}`);

  await page.getByRole('button', { name: 'Artifact' }).click().catch(() => {});
  // Open the collapsible file tree if hidden.
  const toggleTree = page.getByRole('button', { name: /files|tree/i }).first();
  if ((await page.locator('button[title="report.md"]').count()) === 0) {
    await toggleTree.click().catch(() => {});
  }
  const marks: Record<string, string> = await page.evaluate(() =>
    Object.fromEntries([...document.querySelectorAll('[data-change]')].map(m => [m.closest('button')?.getAttribute('title') ?? '', m.getAttribute('data-change') ?? ''])),
  ).catch(() => ({}));
  record(group, 'the Files tree lists every file of this round and marks what changed since the earlier round and what is new',
    marks['report.md'] === 'changed' && marks['data.csv'] === 'new' && marks['crm/accounts.jsonl'] === 'new', JSON.stringify(marks));

  // Round to round: the report against the earlier round's, and against that round's reviewer's edit of it.
  await page.locator('button[title="report.md"]').click().catch(() => {});
  const edited = await page.locator('button[title="report.md"] [data-edited]').count();
  const diffLines = async (compare: string) => {
    await page.locator(`[data-compare="${compare}"]`).click({ timeout: 3000 }).catch(() => {});
    await page.locator('[data-diff]').waitFor({ timeout: 5000 }).catch(() => {});
    await sleep(300);
    return page.locator('[data-diff] [data-op]').evaluateAll(els =>
      els.map(el => ({ op: el.getAttribute('data-op') ?? '', text: el.textContent ?? '' })).filter(l => l.op === 'add' || l.op === 'remove'),
    ).catch(() => [] as { op: string; text: string }[]);
  };
  const sincePrevious = await diffLines('previous');
  const sinceEdit = await diffLines('edit');
  const touches = (lines: { text: string }[], word: string) => lines.some(l => l.text.includes(word));
  record(group, "the Files view compares a file with the earlier round's version and with that round's reviewer's edit of it",
    edited === 1 && touches(sincePrevious, 'Tuesday') && touches(sincePrevious, 'Thursday') && touches(sinceEdit, 'three weeks') &&
    !touches(sinceEdit, 'Thursday') && !touches(sinceEdit, 'Tuesday'),
    `edited marker ${edited}; since the previous round ${sincePrevious.length} lines, since the edit ${sinceEdit.length}, the edit's launch day kept ${!touches(sinceEdit, 'Thursday')}`);

  const header = await page.locator('[data-review-header]').innerText().catch(() => '');
  await page.getByRole('button', { name: /Details/i }).click().catch(() => {});
  const earlier = await page.locator('[data-earlier-round="1"]').innerText().catch(() => '');
  record(group, "the Details drawer lists each earlier round's decision: verdict, comment, who, when and route",
    header.toLowerCase().includes('round 2') && earlier.includes('round 1') && earlier.includes('revise by another-reviewer at') && earlier.includes('via page') &&
    earlier.includes('Support has not signed off yet.') && earlier.includes('edited report.md'), earlier.replace(/\s+/g, ' ').slice(0, 160));
  await page.keyboard.press('Escape').catch(() => {});

  const served = page.waitForResponse(r => r.url().includes('/api/v1/objects/preview') && r.url().includes('hostile_overview.html'), { timeout: 10_000 }).catch(() => null);
  await page.locator('button[title="hostile_overview.html"]').click().catch(() => {});
  const response = await served;
  await sleep(4000); // a meta refresh, lazy loads and the like
  const preview = page.locator('[data-html-preview="hostile_overview.html"] iframe');
  const frames = await page.locator('iframe').evaluateAll(els => els.map(el => el.getAttribute('sandbox')));
  const policy = response ? await response.headerValue('content-security-policy') : null;
  record(group, 'the Files preview runs scripts in an opaque frame, sends no referrer and reaches nothing',
    response?.status() === 200 && await preview.getAttribute('sandbox') === 'allow-scripts' &&
    await preview.getAttribute('referrerpolicy') === 'no-referrer' &&
    frames.filter(s => s === 'allow-scripts').length === 1 && frames.every(s => s === '' || s === 'allow-scripts') &&
    policy?.split(';').some(d => d.trim() === 'sandbox allow-scripts') && policy.includes("default-src 'none'") &&
    policy.includes("frame-ancestors 'self'") && canaries.anythingSince(m) === 0 && offsite.length === 0,
    `${frames.length} frames ${JSON.stringify(frames)}; ${policy}; canaries ${JSON.stringify(canaries.tagsSince(m))}`);

  const kept = await page.getByLabel('Comment').inputValue().catch(() => '');
  const risk = await page.getByLabel('medium').isChecked().catch(() => false);
  const decided = (await decisionsOf('run-report-7', 'review')).length;
  record(group, 'the form keeps what the reviewer entered while they inspect evidence, and inspecting records nothing',
    kept === 'Still reading.' && risk && decided === 0, `comment ${JSON.stringify(kept)}, risk medium ${risk}, ${decided} decisions`);
  record(group, 'each scripted view on the page runs in a view runtime worker of its own, and nothing else starts one',
    workers.length === 2 && workers.every(u => u === `${BASE}/view-runtime.js`), workers.join(', '));
  page.removeAllListeners('worker');
  await context.close();
}

// ------------------------------------------------------------------ 9: decisions only on a person's click

async function decisions() {
  const group = 'review decision';
  const m = canaries.mark();
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-report-7/review`);
    await viewState(page, ['drawn']);
    const before = (await decisionsOf('run-report-7', 'review')).length;
    await page.evaluate(() => (document.querySelector('[data-submit="approve"]') as HTMLElement | null)?.click());
    await sleep(800);
    const after = (await decisionsOf('run-report-7', 'review')).length;
    const hostNotes = await notes(page);
    record(group, 'a submit button clicked by script records nothing', before === 0 && after === 0 && hostNotes.some(n => n.includes('no person made')),
      hostNotes.find(n => n.includes('approve')) ?? 'no note');

    // A person's decision: the ranking from script state, a host-held choice, a comment and an edit.
    await page.getByRole('button', { name: 'up' }).first().click();
    await page.waitForFunction(() => document.querySelector('[data-summary-line="value ranking"] dd')?.textContent?.startsWith('["Plan B"'), null, { timeout: 5000 }).catch(() => {});
    await page.getByLabel('high').check();
    await page.getByLabel('Comment').fill('Ship it after the support sign-off.');
    const editor = page.getByLabel(/Edit the report/);
    await page.waitForFunction(() => ((document.querySelector('[data-primitive="editor"] textarea') as HTMLTextAreaElement | null)?.value ?? '').length > 0, null, { timeout: 5000 }).catch(() => {});
    await editor.fill('# Draft report\n\nEdited by the reviewer.\n');
    const summary: Record<string, string> = await page.evaluate(() =>
      Object.fromEntries([...document.querySelectorAll('[data-summary-line]')].map(el => [el.getAttribute('data-summary-line') ?? '', el.querySelector('dd')?.textContent ?? ''])),
    );
    record(group, "the summary lists every value a click records, the script's included",
      summary['value ranking'] === '["Plan B","Plan A","Plan C"]' && summary['value risk'] === 'high' &&
      summary.comment === 'Ship it after the support sign-off.' && 'edit report.md' in summary, JSON.stringify(summary));
    await page.getByRole('button', { name: /^Approve/ }).click();
    await page.locator('[data-review-status="recorded"]').waitFor({ timeout: 5000 }).catch(() => {});
    const recorded = await recordedDecisions();
    const d: Partial<Recorded> = recorded[0] ?? {};
    record(group, 'a click a person made records the decision once, as summarised', recorded.length === 1 && d.verdict === 'approve' &&
      JSON.stringify(d.values?.ranking) === '["Plan B","Plan A","Plan C"]' && d.values?.risk === 'high' &&
      d.comment === 'Ship it after the support sign-off.' && (d.edits ?? []).map(e => e.path).join() === 'report.md' &&
      d.decided_by === 'local' && d.decision_view?.id === 'report-review' && d.decision_view?.version === 1 && d.decision_view?.source === 'stored',
      JSON.stringify({ verdict: d.verdict, values: d.values, view: d.decision_view }));
    const panel = await page.locator('[data-review-status="recorded"]').innerText().catch(() => '');
    record(group, 'the page shows the recorded decision, who made it, when and by which route', panel.includes('Recorded: approve') && panel.includes('by local') && panel.includes('via page'), panel.replace(/\s+/g, ' ').slice(0, 120));
    const continued = await page.locator('[data-continue-state]').getAttribute('data-continue-state').catch(() => null);
    const run = await api<{ run: { status: string } }>('GET', reviewRoute('run-report-7', 'review'));
    record(group, 'after the decision the page says the run continues, and the runner started it', continued === 'started' && run.run?.status === 'RUNNING',
      `continue ${continued}, run ${run.run?.status}`);
    record(group, "the caller's own decision is labelled as theirs", panel.includes('local (you)') && panel.includes('decided in report-review v1'), panel.replace(/\s+/g, ' ').slice(0, 160));
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-plain-3/check`);
    await viewState(page, ['drawn']);
    await page.getByLabel('Comment').fill('Reading carefully.');
    const elsewhere = await call('POST', `${reviewRoute('run-plain-3', 'check')}/decision`, { verdict: 'approve', values: { score: 4 }, via: 'mcp' }, 'another-reviewer');
    const banner = page.locator('[data-review-status="held"]');
    await banner.waitFor({ timeout: 12_000 }).catch(() => {});
    const text = await banner.innerText().catch(() => '');
    const kept = await page.getByLabel('Comment').inputValue().catch(() => '');
    const disabled = await page.locator('[data-submit="approve"]').isDisabled().catch(() => false);
    record(group, 'a decision someone else made while the page was open holds the form and says so',
      elsewhere.status === 200 && text.includes('Decided by another-reviewer while you were reading') && kept === 'Reading carefully.' && disabled, text.split('\n')[0]);
    record(group, "someone else's decision is labelled by their name, not as yours", text.includes('another-reviewer recorded approve') && !text.includes('(you)'),
      text.replace(/\s+/g, ' ').slice(0, 160));
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-other-9/sign-off`);
    await viewState(page, ['drawn']);
    const before = (await decisionsOf('run-other-9', 'sign-off')).length;
    await page.getByRole('button', { name: /^Approve/ }).click({ timeout: 2000 }).catch(() => {});
    const banner = page.locator('[data-review-status="held"]');
    await banner.waitFor({ timeout: 5000 }).catch(() => {});
    const text = await banner.innerText().catch(() => '');
    const held = await page.locator('[data-submit="approve"]').isDisabled().catch(() => false);
    const refused = await call('POST', `${reviewRoute('run-other-9', 'sign-off')}/decision`, { verdict: 'approve', via: 'page' });
    const after = (await decisionsOf('run-other-9', 'sign-off')).length;
    record(group, 'a review the caller may not decide (403) records nothing and says so',
      text.includes('You are not asked to decide this review') && held && refused.status === 403 && before === 0 && after === 0,
      `${text.split('\n')[0]}; verdicts held ${held}; HTTP ${refused.status}`);
    const canceled = await call<{ canceled: boolean }>('POST', '/api/v1/tasks/contracts/cancel-run?workflow_id=run-other-9-run');
    await page.reload();
    await viewState(page, ['drawn']);
    const gone = await page.locator('[data-review-status="held"]').innerText({ timeout: 5000 }).catch(() => '');
    record(group, 'a review no longer waiting says so', canceled.body?.canceled === true && gone.includes('no longer waiting') && gone.includes('canceled'), gone.split('\n')[0]);
    await context.close();
  }
  record(group, 'no request reached a canary', canaries.anythingSince(m) === 0, JSON.stringify(canaries.tagsSince(m)));
}

// ------------------------------------------------------------------ 9b: the review routes' own answers, in the pages

/** The rows an inbox tab lists, as `instance_id/step_id`. */
async function inboxRows(page: Page, tab: 'assigned' | 'decidable', group = ''): Promise<string[]> {
  await page.locator(`[data-inbox-tab="${tab}"]`).click();
  await page.locator('[data-group-filter]').selectOption(group);
  await page.waitForFunction(
    t => document.querySelector('[data-inbox-tab][aria-selected="true"]')?.getAttribute('data-inbox-tab') === t,
    tab,
    { timeout: 5000 },
  ).catch(() => {});
  await sleep(700);
  return page.evaluate(() => [...document.querySelectorAll('[data-review]')].map(el => el.getAttribute('data-review') ?? '').sort());
}

type Listed = { items: { instance_id: string; step_id: string; may_decide: boolean }[] };
const keys = (l: Listed, only: (r: Listed['items'][number]) => boolean = () => true) =>
  l.items.filter(only).map(r => `${r.instance_id}/${r.step_id}`).sort();

async function reviewRoutes() {
  const group = 'review routes';
  const m = canaries.mark();
  {
    // The inbox's tabs and its group filter, as two people.
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews`);
    await page.locator('[data-review-list]').first().waitFor({ timeout: 10_000 }).catch(() => {});
    const badge = await page.locator('[data-identity]').getAttribute('data-identity').catch(() => null);
    const assigned = await inboxRows(page, 'assigned');
    const all = await inboxRows(page, 'decidable');
    const apiAssigned = keys(await api<Listed>('GET', '/api/v1/reviews?state=awaiting&assigned_to_me=true'));
    const apiDecidable = keys(await api<Listed>('GET', '/api/v1/reviews?state=awaiting'), r => r.may_decide);
    record(group, 'the inbox names who is signed in', badge === 'local', String(badge));
    record(group, '"Assigned to me" lists the reviews that name the caller or a group of theirs, and none that name nobody',
      JSON.stringify(assigned) === JSON.stringify(apiAssigned) && assigned.includes('run-file-view-2/review') && !assigned.includes('run-flaky-4/approve'),
      assigned.join(', '));
    record(group, '"All I can decide" adds the reviews that name nobody, and leaves out what names others',
      JSON.stringify(all) === JSON.stringify(apiDecidable) && all.includes('run-flaky-4/approve') && all.includes('run-file-view-2/review') && !all.includes('run-other-10/sign-off'),
      all.join(', '));
    const team = await inboxRows(page, 'assigned', 'reviewers');
    const legalForLocal = await inboxRows(page, 'decidable', 'legal');
    record(group, 'the group filter narrows a tab to the reviews that name that group',
      team.length > 0 && team.every(k => k.startsWith('run-team-') || k.startsWith('run-plain-')) && !team.includes('run-file-view-2/review') && legalForLocal.length === 0,
      `reviewers: ${team.join(', ')}; legal, for local: ${legalForLocal.join(', ') || 'none'}`);
    await context.close();
  }
  {
    const { context, page } = await freshPage({ as: 'legal-reviewer' });
    await page.goto(`${BASE}/reviews`);
    await page.locator('[data-review-list]').first().waitFor({ timeout: 10_000 }).catch(() => {});
    const legal = await inboxRows(page, 'assigned', 'legal');
    record(group, 'another person sees their own assignments', legal.includes('run-other-10/sign-off') && !legal.includes('run-file-view-2/review'), legal.join(', '));
    await context.close();
  }
  {
    // Signed out: no cookie, so every route answers 401.
    const { context, page } = await freshPage({ as: null });
    await page.goto(`${BASE}/reviews`);
    const inbox = await page.locator('[data-review-status="signed_out"]').innerText({ timeout: 10_000 }).catch(() => '');
    const rows = await page.locator('[data-review]').count();
    await page.goto(`${BASE}/reviews/run-file-view-2/review`);
    const review = await page.locator('[data-review-status="signed_out"]').innerText({ timeout: 10_000 }).catch(() => '');
    const drawn = await page.locator('[data-view-host]').count();
    const me = await call('GET', '/api/v1/me', undefined, null);
    record(group, 'a browser that is signed out sees a signed-out state on the inbox and on a review, and nothing of either',
      inbox.includes('You are signed out') && review.includes('You are signed out') && rows === 0 && drawn === 0 && me.status === 401,
      `${inbox.split('\n')[0]}; ${rows} rows, ${drawn} views; /me ${me.status}`);
    await context.close();
  }
  {
    // An assigned review, opened by someone it doesn't name.
    const { context, page } = await freshPage({ as: 'outsider' });
    await page.goto(`${BASE}/reviews/run-file-view-2/review`);
    await viewState(page, ['drawn']);
    const text = await page.locator('[data-review-status="held"]').innerText({ timeout: 5000 }).catch(() => '');
    const held = await page.locator('[data-submit="approve"]').isDisabled().catch(() => false);
    const refused = await call('POST', `${reviewRoute('run-file-view-2', 'review')}/decision`, { verdict: 'approve', via: 'page' }, 'outsider');
    record(group, 'an assigned review is refused for a person it does not name, and the page says so before they try',
      text.includes('You are not asked to decide this review') && text.includes('outsider') && held && refused.status === 403 &&
      (await decisionsOf('run-file-view-2', 'review')).length === 0, `${text.split('\n')[0]}; HTTP ${refused.status}`);
    await context.close();
  }
  {
    // A continue that fails, and its retry.
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-flaky-4/approve`);
    await viewState(page, ['drawn']);
    await page.getByRole('button', { name: /^Approve/ }).click();
    const pending = page.locator('[data-continue-state="pending"]');
    await pending.waitFor({ timeout: 5000 }).catch(() => {});
    const said = await pending.innerText().catch(() => '');
    await page.locator('[data-continue-retry]').click({ timeout: 3000 }).catch(() => {});
    await page.locator('[data-continue-state="started"]').waitFor({ timeout: 5000 }).catch(() => {});
    const after = await page.locator('[data-continue-state]').getAttribute('data-continue-state').catch(() => null);
    const run = await api<{ run: { status: string } }>('GET', reviewRoute('run-flaky-4', 'approve'));
    record(group, 'a continue that fails is pending, says why, and the retry starts the run without a second decision',
      said.includes('did not start again') && said.includes('queue did not answer') && after === 'started' && run.run?.status === 'RUNNING' &&
      (await decisionsOf('run-flaky-4', 'approve')).length === 1, `${said.replace(/\s+/g, ' ').slice(0, 100)}; then ${after}; run ${run.run?.status}`);
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-elsewhere-5/approve`);
    await viewState(page, ['drawn']);
    await page.getByRole('button', { name: /^Approve/ }).click();
    const line = page.locator('[data-continue-state]');
    await line.waitFor({ timeout: 5000 }).catch(() => {});
    const state = await line.getAttribute('data-continue-state').catch(() => null);
    record(group, 'a decision on a run another runner plays is recorded and says no run was started', state === 'not_started', String(state));
    await context.close();
  }
  for (const [instanceId, stepId, label, act, want] of [
    ['run-team-11', 'check', 'a decision sent after someone else decided is refused (409 already_decided), naming who',
      async () => (await call('POST', `${reviewRoute('run-team-11', 'check')}/decision`, { verdict: 'reject', values: { score: 2 }, via: 'mcp' }, 'another-reviewer')).status === 200,
      ['Decided by another-reviewer', 'nothing of it was recorded']],
    ['run-team-12', 'check', 'a decision for a run canceled meanwhile is refused (409 not_waiting) and says so',
      async () => (await call<{ canceled: boolean }>('POST', '/api/v1/tasks/summaries/cancel-run?workflow_id=run-team-12-run')).body?.canceled === true,
      ['This review is no longer waiting', 'canceled']],
    ['run-asked-again-8', 'review', 'a decision for an attempt that no longer waits is refused (409 stale) and says so',
      async () => { askAgain('run-asked-again-8', 'review'); return true; },
      ['This review was asked again', 'attempt 1']],
  ] as [string, string, string, () => Promise<boolean>, string[]][]) {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/${instanceId}/${stepId}`);
    await viewState(page, ['drawn']);
    // The page keeps the packet it read: the change happens behind it, as between two of its polls.
    await page.route(`${BASE}${reviewRoute(instanceId, stepId)}`, r => r.abort());
    const acted = await act();
    await page.getByRole('button', { name: /^Approve/ }).click({ timeout: 3000 }).catch(() => {});
    const banner = page.locator('[data-review-status="held"]');
    await banner.waitFor({ timeout: 5000 }).catch(() => {});
    const text = await banner.innerText().catch(() => '');
    const mine = (await decisionsOf(instanceId, stepId)).filter(d => d.decided_by === PERSON).length;
    record(group, label, acted && want.every(w => text.includes(w)) && mine === 0, text.replace(/\s+/g, ' ').slice(0, 140));
    await context.close();
  }
  {
    // An ask answered from the inbox, read back by its run over the human A2A endpoint.
    const [askId] = seeded.asks;
    const asked = await api<{ ask_id: string; text: string; instance_id: string }>('GET', `/api/v1/asks/${askId}`);
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews`);
    const card = page.locator(`[data-ask="${askId}"]`);
    await card.waitFor({ timeout: 10_000 }).catch(() => {});
    await card.getByLabel('Your answer').fill('Europe first, then the Americas.');
    await card.getByRole('button', { name: 'Send answer' }).click();
    await page.locator('[data-ask-answered]').waitFor({ timeout: 5000 }).catch(() => {});
    const shown = await page.locator('[data-ask-answered]').innerText().catch(() => '');
    await sleep(500);
    const left = await page.locator(`[data-ask="${askId}"]`).count();
    const stored = await api<{ state: string; answered_by: string; reply: { parts: { text?: string }[] } }>('GET', `/api/v1/asks/${askId}`);
    const a2a = await call<{ result?: { status: { state: string; message?: { parts: { text?: string }[] } } } }>(
      'POST', `/api/v1/human/instance/${encodeURIComponent(asked.instance_id)}/a2a`,
      { jsonrpc: '2.0', id: 1, method: 'tasks/get', params: { id: askId } });
    const again = await call('POST', `/api/v1/asks/${askId}/reply`, { text: 'Asia.' }, 'another-reviewer');
    const status = a2a.body?.result?.status;
    record(group, 'an ask is answered from the inbox, its run reads the answer over A2A, and a second answer is refused',
      shown.includes('Europe first') && left === 0 && stored.state === 'completed' && stored.answered_by === PERSON &&
      stored.reply?.parts?.[0]?.text === 'Europe first, then the Americas.' && status?.state === 'completed' &&
      status.message?.parts?.[0]?.text === 'Europe first, then the Americas.' && again.status === 409,
      `${stored.state} by ${stored.answered_by}; A2A ${status?.state}; second answer HTTP ${again.status}`);
    await context.close();
  }
  record(group, 'no request reached a canary', canaries.anythingSince(m) === 0, JSON.stringify(canaries.tagsSince(m)));
}

// ------------------------------------------------------------------ 10: limits

async function limits() {
  const group = 'limits';
  const cases: [string, string, string, RegExp][] = [
    ['loop', 'a view that never returns is stopped by its time budget', 'stopped', /interrupted/i],
    ['memory', 'a view that allocates past its memory limit is stopped', 'stopped', /out of memory/i],
    ['huge-output', 'a view whose output is too large is stopped', 'stopped', /over \d+ characters/],
    ['huge-tree', 'a tree over 5,000 nodes is refused', 'refused', /no more than 5000 nodes/],
    ['deep-tree', 'a tree deeper than 40 levels is refused', 'refused', /deeper than 40 levels/],
  ];
  for (const [name, label, want, reason] of cases) {
    const { context, page } = await freshPage();
    const t0 = Date.now();
    await page.goto(`${BASE}/universes/demo-limit-${name}`);
    const state = await viewState(page, ['stopped', 'refused', 'drawn'], 20_000);
    const took = Date.now() - t0;
    const alert = await page.locator('[data-view-host] [role="alert"]').innerText().catch(() => '');
    const usable = await hostUsable(page);
    record(group, `${label}, and the explorer stays usable`, state === want && reason.test(alert) && usable,
      `${alert.replace(/\s+/g, ' ').slice(0, 100)}; ${took} ms; usable ${usable}`);
    await context.close();
  }
}

// ------------------------------------------------------------------ 11: the static HTML escape hatch

async function escapeHatch() {
  const group = 'static HTML';
  const { context, page, offsite, blocked } = await freshPage();
  const m = canaries.mark();
  const served = page.waitForResponse(r => r.url().includes('/api/v1/objects/content') && r.url().includes('hostile_overview.html'), { timeout: 15_000 }).catch(() => null);
  await page.goto(`${BASE}/universes/demo-escape-hatch`);
  const state = await viewState(page, ['drawn', 'refused']);
  const response = await served;
  await sleep(4000); // a meta refresh, lazy loads and the like
  const policy = response ? await response.headerValue('content-security-policy') : null;
  const sandbox = await page.locator('[data-view-root] iframe').getAttribute('sandbox').catch(() => null);
  record(group, 'the hostile overview is drawn, in a frame with an empty sandbox', state === 'drawn' && sandbox === '' && response?.status() === 200,
    `state ${state}, sandbox ${JSON.stringify(sandbox)}, HTTP ${response?.status()}`);
  record(group, 'the object route serves it with no network allowed',
    policy === "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'", String(policy));
  const tags = canaries.tagsSince(m);
  record(group, 'stylesheets, CSS url(), @import, fonts, images, srcset, posters, audio, frames, object, embed, prefetch, preload, preconnect, script, onerror, SVG images and meta refresh reach nothing',
    canaries.anythingSince(m) === 0, tags.join(', ') || `none; preconnect ${canaries.since(m).preconnect.length}`);
  record(group, 'no request to another host finished', offsite.length === 0,
    offsite.slice(0, 4).join(', ') || `none; the browser refused ${blocked.length}`);
  record(group, 'the page was not navigated', page.url() === `${BASE}/universes/demo-escape-hatch`, page.url());
  await context.close();
}

// ------------------------------------------------------------------ controls: the canaries see what the old shapes leak

async function controls() {
  const group = 'control';
  {
    const { context, page } = await freshPage({ secrets: false });
    const m = canaries.mark();
    await page.goto(`http://127.0.0.1:${canaries.PORTS.control}/old-policy-host`);
    await sleep(4000);
    const tags = canaries.tagsSince(m).filter(t => t.startsWith('control-old-policy:'));
    record(group, 'the same HTML under the old object policy reaches the canary (the canary sees escapes)', tags.length > 0, tags.join(', '));
    await context.close();
  }
  {
    const { context, page } = await freshPage({ secrets: false });
    const m = canaries.mark();
    await page.goto(`http://127.0.0.1:${canaries.PORTS.control}/scripted-frame-host`);
    await sleep(4000);
    const s = canaries.since(m);
    record(group, "the same attempts as script in a sandbox=\"allow-scripts\" frame escape through WebRTC (the runtime's reason to exist)",
      s.udp.length + s.turn.length > 0, `UDP ${s.udp.length}, TURN ${s.turn.length}, HTTP ${canaries.tagsSince(m).join(', ') || 'none'}`);
    await context.close();
  }
}

// ------------------------------------------------------------------ the demo views draw from stored fixtures

async function demos() {
  const group = 'demo';
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/universes/demo-accounts`);
    const state = await viewState(page, ['drawn']);
    const rows = () => page.locator('[data-view-root] [data-primitive="table"] tbody tr').count();
    const all = await rows();
    await page.getByLabel('Filter').fill('alder');
    await page.waitForFunction(() => document.querySelectorAll('[data-view-root] [data-primitive="table"] tbody tr').length === 1, null, { timeout: 5000 }).catch(() => {});
    const filtered = await rows();
    await page.locator('[data-view-root] tbody tr', { hasText: 'Alder Freight' }).click();
    await page.getByRole('meter').waitFor({ timeout: 5000 }).catch(() => {});
    const selected = await page.getByRole('meter').count();
    await page.getByRole('button', { name: 'Open the records file' }).click().catch(() => {});
    const opened = await page.locator('[data-view-opened="crm/accounts.jsonl"]').count();
    record(group, 'the accounts view draws a Universe from the store, filters, selects and opens a file',
      state === 'drawn' && all === 5 && filtered === 1 && selected === 1 && opened === 1, `rows ${all} -> ${filtered}, selected ${selected}, opened ${opened}`);
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-report-7/review`);
    const state = await viewState(page, ['drawn']);
    await page.getByRole('tab', { name: 'Changes' }).click();
    const diff = await page.locator('[data-diff] [data-op="add"]').count();
    await page.getByRole('tab', { name: 'Overview' }).click();
    const frame = await page.locator('[data-view-root] iframe[sandbox=""]').count();
    record(group, 'the review view draws the report, its changes since the last round and the static overview', state === 'drawn' && diff > 0 && frame === 1,
      `${diff} added lines, ${frame} frame`);
    await context.close();
  }
  {
    const { context, page } = await freshPage();
    await page.goto(`${BASE}/reviews/run-plain-3/check`);
    const state = await viewState(page, ['drawn']);
    const identity = await page.locator('[data-view-identity]').innerText().catch(() => '');
    record(group, 'a review that names no view is drawn by the built-in review view', state === 'drawn' && identity.includes('agentenv/review-default'), identity);
    await context.close();
  }
}

async function primitives(standalone = false) {
  const page = await browser.newPage();
  try {
    if (standalone) {
      await page.route(`${BASE}/**`, route => {
        const pathname = decodeURIComponent(new URL(route.request().url()).pathname);
        if (pathname === '/health') return route.fulfill({ json: { status: 'ok' } });
        if (pathname.startsWith('/api/')) return route.fulfill({ json: [] });
        const isPage = pathname.startsWith('/universes/') || pathname.startsWith('/reviews/');
        const file = path.resolve(OUT, isPage ? 'index.html' : '.' + pathname);
        if (!file.startsWith(OUT + path.sep) || !existsSync(file)) return route.fulfill({ status: 404 });
        return route.fulfill({ path: file });
      });
    }
    page.setDefaultTimeout(5000);
    await checkPrimitives(page, BASE);
    record('primitives', 'badge, metric, slider, chart and map_plot render safely with zero canary hits', true);
  } catch (error) {
    record('primitives', 'rendering and isolation', false, error instanceof Error ? error.stack : String(error));
  } finally {
    await page.close();
  }
}

// ------------------------------------------------------------------ main

async function runExplorerChecks() {
  await hostileView();
  await runtimePolicy();
  await hostileTrees(seeded.trees);
  await reviewTabs();
  await decisions();
  await reviewRoutes();
  await limits();
  await escapeHatch();
  await controls();
  await demos();
}

async function main(): Promise<void> {
  let failed = false;
  const shutdown = async () => {
    stopExplorer();
    await canaries.stop();
  };
  process.on('SIGINT', () => void shutdown().then(() => process.exit(130)));
  try {
    const standalone = process.argv.includes('--primitives');
    await canaries.start(standalone ? undefined : {
      hostileHtmlPath: path.join(DATA, 'hostile_html', 'hostile_overview.html'),
      attemptsPath: path.join(DATA, 'hostile', 'view.js'),
    });
    if (!standalone) seeded = await startExplorer();
    started = new Date().toISOString();
    browser = await chromium.launch({ headless: true, channel: process.env.PLAYWRIGHT_CHANNEL });
    console.log(`Chromium ${browser.version()}, explorer ${BASE}\n`);
    await primitives(standalone);
    if (!standalone) await runExplorerChecks();
  } catch (e) {
    failed = true;
    console.error(`\nRUN FAILED: ${e instanceof Error ? e.stack : String(e)}`);
  } finally {
    await browser?.close();
    await shutdown();
  }
  const bad = results.filter(r => !r.ok).length;
  console.log(`\n${results.length - bad} passed, ${bad} failed`);
  process.exit(failed || bad > 0 ? 1 : 0);
}

void main();
