/** Markdown as the view host's `markdown` primitive draws it: blocks and styled runs of text, and nothing else. Links
 *  and images become text that names their address, so nothing is fetched or followed, and raw HTML is text. */

export type Inline = { text: string; style?: 'strong' | 'em' | 'code' | 'muted' };
export type Block =
  | { kind: 'heading'; level: 1 | 2 | 3 | 4; inlines: Inline[] }
  | { kind: 'paragraph'; inlines: Inline[] }
  | { kind: 'list'; ordered: boolean; items: Inline[][] }
  | { kind: 'quote'; inlines: Inline[] }
  | { kind: 'code'; text: string };

const INLINE =
  /(`[^`]+`|!\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\([^)]*\)|\*\*[^*]+\*\*|\*[^*\s](?:[^*]*[^*\s])?\*|(?<![A-Za-z0-9_])_[^_\s](?:[^_]*[^_\s])?_(?![A-Za-z0-9_]))/;

export function inlines(text: string): Inline[] {
  const out: Inline[] = [];
  for (const part of text.split(INLINE)) {
    if (!part) continue;
    let m: RegExpMatchArray | null;
    if ((m = part.match(/^!\[([^\]]*)\]\(([^)]*)\)$/)))
      out.push({ text: `[image: ${m[1]} (${m[2]})]`, style: 'muted' });
    else if ((m = part.match(/^\[([^\]]*)\]\(([^)]*)\)$/)))
      out.push({ text: `${m[1]} (${m[2]})` });
    else if (/^\*\*[^*]+\*\*$/.test(part)) out.push({ text: part.slice(2, -2), style: 'strong' });
    else if (/^`[^`]+`$/.test(part)) out.push({ text: part.slice(1, -1), style: 'code' });
    else if (/^(\*[^*\s](?:[^*]*[^*\s])?\*|_[^_\s](?:[^_]*[^_\s])?_)$/.test(part)) out.push({ text: part.slice(1, -1), style: 'em' });
    else out.push({ text: part });
  }
  return out;
}

export function markdownBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i]!;
    if (!line.trim()) {
      i++;
      continue;
    }
    if (/^```/.test(line)) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i]!)) body.push(lines[i++]!);
      i++;
      blocks.push({ kind: 'code', text: body.join('\n') });
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = Math.min(heading[1]!.length, 4) as 1 | 2 | 3 | 4;
      blocks.push({ kind: 'heading', level, inlines: inlines(heading[2]!) });
      i++;
      continue;
    }
    if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) {
      const ordered = /^\s*\d+[.)]\s+/.test(line);
      const items: Inline[][] = [];
      while (i < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i]!)) {
        items.push(inlines(lines[i]!.replace(/^\s*([-*+]|\d+[.)])\s+/, '')));
        i++;
      }
      blocks.push({ kind: 'list', ordered, items });
      continue;
    }
    if (/^>\s?/.test(line)) {
      const body: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i]!)) body.push(lines[i++]!.replace(/^>\s?/, ''));
      blocks.push({ kind: 'quote', inlines: inlines(body.join(' ')) });
      continue;
    }
    const body: string[] = [];
    while (
      i < lines.length &&
      lines[i]!.trim() &&
      !/^(```|#{1,6}\s|>\s?|\s*([-*+]|\d+[.)])\s+)/.test(lines[i]!)
    )
      body.push(lines[i++]!);
    blocks.push({ kind: 'paragraph', inlines: inlines(body.join(' ')) });
  }
  return blocks;
}
