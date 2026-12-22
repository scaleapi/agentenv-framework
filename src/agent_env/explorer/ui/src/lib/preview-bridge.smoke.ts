import assert from 'node:assert/strict';
import { createPreviewBridgeResponder, resolveBridgePath } from './preview-bridge';

for (const path of ['', '../secret', '/../etc', 'a/../../b', 'a\\b', 'a\nb', '\u0000', '\ud800', '/', '.']) {
  assert.equal(resolveBridgePath(path, ''), null, JSON.stringify(path));
}
assert.equal(resolveBridgePath('./photo.png', 'pages/one'), 'pages/one/photo.png');
assert.equal(resolveBridgePath('../photo.png', 'pages/one'), 'pages/photo.png');
assert.equal(resolveBridgePath('/photo.png', 'pages/one'), 'photo.png');
assert.equal(resolveBridgePath('a//./b', ''), 'a/b');
assert.equal(resolveBridgePath('a/😀', ''), 'a/😀');

const files = [
  { path: 'data.json', objectUrl: 'mem://a b', contentType: 'application/json' },
  { path: 'pages/index.html', objectUrl: 'mem://page', contentType: 'text/html' },
];
const message = { agentenv: 1, id: '1', type: 'hello' };
const read = { harbor: 1, id: 2, type: 'file', path: '../data.json' };
function fixture() {
  const replies: Record<string, unknown>[] = [];
  const respond = createPreviewBridgeResponder({
    files, pageDir: 'pages',
    postMessage(reply, transfer) {
      if (reply.bytes) assert.equal(transfer[0], reply.bytes);
      replies.push(reply);
    },
  });
  return { respond, replies };
}

async function main() {
  const { respond, replies } = fixture();
  for (const type of ['submit', 'decide', 'verdict', 'unknown', 'getDraftValues', 'setDraftValues']) {
    await respond({ ...message, type, values: {} });
  }
  await respond({ ...message, agentenv: 2 });
  await respond({ ...read, path: 'x'.repeat(1025) });
  assert.equal(replies.length, 0);
  await respond(message);
  assert.deepEqual(replies.pop(), { ...message, ok: true });
  await respond({ ...message, type: 'list_files' });
  assert.deepEqual(replies.pop()?.files, [
    { path: 'data.json', contentType: 'application/json' },
    { path: 'pages/index.html', contentType: 'text/html' },
  ]);
  await respond({ ...read, path: '/other-service/data.json' });
  assert.equal(replies.pop()?.ok, false);
  const original = globalThis.fetch;
  const urls: string[] = [];
  let size = 2;
  globalThis.fetch = async input => {
    urls.push(String(input));
    return new Response(new Uint8Array(size));
  };
  try {
    await respond(read);
    assert.equal(urls.length, 1);
    assert.ok(urls[0]?.endsWith('/api/v1/objects/content?object_url=mem%3A%2F%2Fa%20b'));
    assert.deepEqual(replies.pop(), {
      harbor: 1, id: 2, type: 'file', ok: true, path: 'data.json',
      contentType: 'application/json', bytes: new ArrayBuffer(2),
    });
    const parallel = fixture();
    await Promise.all(Array.from({ length: 5 }, () => parallel.respond(read)));
    assert.equal(parallel.replies.filter(r => r.ok).length, 4);
    assert.equal(urls.length, 5);

    const mib = 1024 * 1024;
    size = 20 * mib + 1;
    await respond(read);
    assert.equal(replies.pop()?.ok, false);
    const limited = fixture();
    for (size of [20 * mib, 20 * mib, 20 * mib, 4 * mib, 1]) {
      await limited.respond(read);
      assert.equal(limited.replies.pop()?.ok, size !== 1);
    }
  } finally {
    globalThis.fetch = original;
  }
  const capped = fixture();
  for (let i = 0; i < 501; i++) await capped.respond({ ...message, id: i });
  assert.equal(capped.replies.filter(r => r.ok).length, 500);

  let values: Record<string, unknown> = {};
  const review = {
    getDraftValues: () => values,
    onSetDraftValues(next: Record<string, unknown>) {
      values = next;
      return { valid: false, errors: ['Choose another item'] };
    },
  };
  const update = { ...message, type: 'setDraftValues', values: { picks: [1, 2] } };
  const loading = { ...review, draftRevision: 0 };
  await respond({ ...message, type: 'getDraftValues' }, loading);
  assert.deepEqual(replies.pop()?.values, {});
  await respond(update, loading);
  assert.equal(replies.pop()?.ok, false);
  assert.deepEqual(values, {});
  const pending = respond(update, review);
  assert.deepEqual(values, update.values);
  await pending;
  assert.deepEqual(replies.pop(), {
    agentenv: 1, id: '1', type: 'setDraftValues', ok: true, valid: false, errors: ['Choose another item'],
  });
  await respond({ harbor: 1, id: 2, type: 'getDraftValues' }, review);
  assert.deepEqual(replies.pop(), { harbor: 1, id: 2, type: 'getDraftValues', ok: true, values: update.values });
  for (const type of ['submit', 'decide', 'verdict']) await respond({ ...update, type }, review);
  assert.equal(replies.length, 0);
  for (const bad of [{ long: 'é'.repeat(256 * 1024) }, { value: 1n }]) {
    await respond({ ...update, values: bad }, review);
    assert.equal(replies.pop()?.ok, false);
  }
  assert.deepEqual(values, update.values);
  const exact = { a: 'x'.repeat(512 * 1024 - 8) };
  await respond({ ...update, values: exact }, review);
  assert.equal(replies.pop()?.ok, true);
  await respond({ ...update, values: { a: exact.a + 'x' } }, review);
  assert.equal(replies.pop()?.ok, false);
}

void main().then(() => console.log('All preview bridge smoke tests passed.'));
