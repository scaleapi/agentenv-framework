/**
 * Smoke test for the Markdown the view host's `markdown` primitive draws: headings, paragraphs, lists, quotes, code,
 * bold, italics and inline code, with links and images drawn as text naming their address and raw HTML as text.
 *
 * Runner: npm run test:smoke
 */
import { inlines, markdownBlocks, type Inline } from './view-markdown';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const text = (inlines: Inline[]) => inlines.map(i => i.text).join('');

const blocks = markdownBlocks(
  [
    '# Draft report',
    '',
    'Revenue grew **6%**, see `data.csv` and *the notes*.',
    '',
    '- first',
    '- second with [a link](https://example.com/x)',
    '',
    '1. one',
    '2. two',
    '',
    '> quoted',
    '',
    '```',
    '<script>alert(1)</script>',
    '```',
    '',
    '![chart](http://127.0.0.1:8291/?a=md-image) <img src=x onerror="alert(1)"> [run](javascript:alert(1))',
  ].join('\n'),
);

assert(blocks[0]?.kind === 'heading' && blocks[0].level === 1, 'a heading');
const para = blocks[1];
assert(para?.kind === 'paragraph', 'a paragraph');
if (para?.kind === 'paragraph') {
  assert(para.inlines.some(i => i.style === 'strong' && i.text === '6%'), 'bold');
  assert(para.inlines.some(i => i.style === 'code' && i.text === 'data.csv'), 'inline code');
  assert(para.inlines.some(i => i.style === 'em' && i.text === 'the notes'), 'italics');
}
const bullets = blocks[2];
assert(bullets?.kind === 'list' && !bullets.ordered && bullets.items.length === 2, 'a bullet list');
if (bullets?.kind === 'list')
  assert(text(bullets.items[1] ?? []) === 'second with a link (https://example.com/x)', 'a link is text naming its address');
assert(blocks[3]?.kind === 'list' && blocks[3].ordered, 'a numbered list');
assert(blocks[4]?.kind === 'quote', 'a quote');
assert(blocks[5]?.kind === 'code' && blocks[5].text === '<script>alert(1)</script>', 'a code block keeps markup as text');
const last = blocks[6];
assert(last?.kind === 'paragraph', 'the hostile line is a paragraph');
if (last?.kind === 'paragraph') {
  const shown = text(last.inlines);
  assert(shown.includes('[image: chart (http://127.0.0.1:8291/?a=md-image)]'), 'an image is text naming its address');
  assert(shown.includes('<img src=x onerror="alert(1)">'), 'raw HTML is text');
  assert(shown.includes('run (javascript:alert(1))'), 'a javascript: link is text');
}
const identifiers = 'chart_name, pack_name';
assert(inlines(identifiers).every(i => !i.style) && text(inlines(identifiers)) === identifiers, 'bare identifiers keep underscores');
for (const value of [identifiers, 'chart_name,\npack_name']) {
  const code = inlines('`' + value + '`');
  assert(code.length === 1 && code[0]?.style === 'code' && code[0].text === value, 'code keeps identifiers intact');
}
assert(inlines('_emphasized words_')[0]?.style === 'em', 'standalone underscores mark emphasis');

const json = JSON.stringify(blocks);
assert(!/"(href|src|url)"/.test(json), 'no block or inline carries an address to follow');

if (failures > 0) {
  console.error(`\n${failures} view-markdown assertion(s) failed`);
  process.exit(1);
}
console.log('\nAll view-markdown smoke tests passed.');
