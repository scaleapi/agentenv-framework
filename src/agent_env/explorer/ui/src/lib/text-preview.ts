/** An object's text as a preview shows it: read up to a cap so a giant file doesn't lock the tab, with what was cut
 *  said once in the same words everywhere; and the first bytes of a file too large to read whole. */
import type { PreviewKind } from './file-kinds';

export const TEXT_PREVIEW_CHARS = 64 * 1024;

export type ObjectText = { text: string; cutChars: number };

export async function readObjectText(
  contentUrl: string,
  cap: number = TEXT_PREVIEW_CHARS,
): Promise<ObjectText> {
  const res = await fetch(contentUrl);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const body = await res.text();
  return body.length > cap
    ? { text: body.slice(0, cap), cutChars: body.length - cap }
    : { text: body, cutChars: 0 };
}

export function shownText({ text, cutChars }: ObjectText): string {
  return cutChars > 0
    ? `${text}\n\n…[truncated, ${cutChars} more characters; use Download for the full file]`
    : text;
}

export function textForPreview(read: ObjectText, kind: PreviewKind): string {
  if (kind === 'json' && read.cutChars === 0) {
    try {
      return JSON.stringify(JSON.parse(read.text), null, 2);
    } catch {
      return read.text;
    }
  }
  return shownText(read);
}

/** The first ``bytes`` of an object, asked for as a range and read no further when the whole object comes back. */
export async function readObjectStart(
  contentUrl: string,
  bytes: number,
): Promise<string> {
  const res = await fetch(contentUrl, {
    headers: { Range: `bytes=0-${bytes - 1}` },
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const chunks: Uint8Array[] = [];
  let read = 0;
  const reader = res.body?.getReader();
  while (reader && read < bytes) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    read += value.length;
  }
  await reader?.cancel();
  const start = new Uint8Array(Math.min(read, bytes));
  let at = 0;
  for (const chunk of chunks) {
    const part = chunk.subarray(0, start.length - at);
    start.set(part, at);
    at += part.length;
  }
  return new TextDecoder().decode(start);
}
