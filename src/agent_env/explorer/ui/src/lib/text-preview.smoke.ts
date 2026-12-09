/**
 * Smoke test for reading an object's text for a preview: capped, cut or not, and a large file's start.
 *
 * Runner: npm run test:smoke
 */
import {
  TEXT_PREVIEW_CHARS,
  readObjectStart,
  readObjectText,
  shownText,
  textForPreview,
} from './text-preview';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const dataUrl = (text: string) =>
  `data:text/plain;base64,${Buffer.from(text).toString('base64')}`;

async function main() {
  const short = await readObjectText(dataUrl('hello'));
  assert(
    short.text === 'hello' && short.cutChars === 0,
    'a short object is read whole',
  );
  assert(shownText(short) === 'hello', 'a whole read is shown as it is');

  const long = await readObjectText(
    dataUrl('x'.repeat(TEXT_PREVIEW_CHARS + 10)),
  );
  assert(
    long.text.length === TEXT_PREVIEW_CHARS && long.cutChars === 10,
    'a long object is cut at the cap',
  );
  assert(
    shownText(long).endsWith(
      '\n\n…[truncated, 10 more characters; use Download for the full file]',
    ),
    'a cut read says how much is left and where to get it',
  );

  const capped = await readObjectText(dataUrl('abcdef'), 4);
  assert(
    capped.text === 'abcd' && capped.cutChars === 2,
    'the cap can be chosen',
  );

  let failed = false;
  try {
    await readObjectText('data:text/plain;base64,%%%');
  } catch {
    failed = true;
  }
  assert(failed, 'a read that fails throws');

  assert(
    textForPreview({ text: '{"a":[1]}', cutChars: 0 }, 'json') ===
      '{\n  "a": [\n    1\n  ]\n}',
    'whole JSON is pretty-printed',
  );
  assert(
    textForPreview({ text: '{"a":', cutChars: 0 }, 'json') === '{"a":',
    'JSON that does not parse is shown as it is',
  );
  assert(
    textForPreview({ text: '{"a":', cutChars: 3 }, 'json') ===
      shownText({ text: '{"a":', cutChars: 3 }),
    'cut JSON is shown cut, with the message',
  );
  assert(
    textForPreview({ text: '{"a":1}', cutChars: 0 }, 'text') === '{"a":1}',
    'text is shown as it is',
  );

  const start = await readObjectStart(dataUrl('0123456789'), 4);
  assert(
    start === '0123',
    'the start of an object is its first bytes, even when the whole object comes back',
  );
  const all = await readObjectStart(dataUrl('ab'), 4);
  assert(all === 'ab', 'the start of a short object is all of it');
}

main().then(() => {
  if (failures > 0) {
    console.error(`\n${failures} text-preview assertion(s) failed`);
    process.exit(1);
  }
  console.log('\nAll text-preview smoke tests passed.');
});
