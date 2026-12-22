import { z } from 'zod';
import { objectContentUrl } from '../components/shared';
import type { UniverseFile } from './universe-files';

export const MAX_BRIDGE_REQUESTS = 500;
export const MAX_BRIDGE_BYTES = 64 * 1024 * 1024;
export const MAX_BRIDGE_FILE_BYTES = 20 * 1024 * 1024;
export const MAX_CONCURRENT_READS = 4;
export const MAX_DRAFT_VALUE_BYTES = 512 * 1024;

const request = z.object({
  agentenv: z.literal(1).optional(),
  harbor: z.literal(1).optional(),
  id: z.union([z.string().min(1).max(1024), z.number().finite()]),
}).refine(m => !!m.agentenv !== !!m.harbor).and(z.discriminatedUnion('type', [
  z.object({ type: z.literal('hello') }),
  z.object({ type: z.literal('list_files') }),
  z.object({ type: z.literal('file'), path: z.string().min(1).max(1024) }),
  z.object({ type: z.literal('getDraftValues') }),
  z.object({ type: z.literal('setDraftValues'), values: z.record(z.unknown()) }),
]));

export function resolveBridgePath(path: string, pageDir: string): string | null {
  if (!path || path.length > 1024) return null;
  const scoped = path.startsWith('/') ? path : pageDir + '/' + path;
  if (/[\\\p{Cc}\p{Cs}]/u.test(scoped)) return null;
  const parts: string[] = [];
  for (const part of scoped.split('/')) {
    if (!part || part === '.') continue;
    if (part === '..') {
      if (!parts.pop()) return null;
    } else parts.push(part);
  }
  return parts.join('/') || null;
}

export type PreviewDraft = {
  /** Zero while the saved draft is still loading. */
  draftRevision?: number;
  getDraftValues: () => Record<string, unknown>;
  onSetDraftValues: (values: Record<string, unknown>) => { valid: boolean; errors: string[] };
};

type Options = {
  files: UniverseFile[];
  pageDir: string;
  postMessage: (reply: Record<string, unknown>, transfer: Transferable[]) => void;
  signal?: AbortSignal;
};

/** One budget per loaded document. Charge chunks as they arrive so concurrent reads share the same limit. */
export function createPreviewBridgeResponder({ files, pageDir, postMessage, signal }: Options) {
  const byPath = new Map(files.map(file => [file.path, file]));
  let requests = 0;
  let remaining = MAX_BRIDGE_BYTES;
  let active = 0;

  async function read(objectUrl: string) {
    const response = await fetch(objectContentUrl(objectUrl), { signal });
    if (!response.ok || !response.body) throw new Error('File unavailable');
    if (Number(response.headers.get('content-length')) > Math.min(remaining, MAX_BRIDGE_FILE_BYTES)) {
      void response.body.cancel();
      throw new Error('Read limit exceeded');
    }
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let length = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > MAX_BRIDGE_FILE_BYTES || value.byteLength > remaining) {
        void reader.cancel();
        throw new Error('Read limit exceeded');
      }
      remaining -= value.byteLength;
      chunks.push(value);
    }
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return bytes.buffer;
  }

  return async (data: unknown, reviewDraft?: PreviewDraft) => {
    if (signal?.aborted || requests >= MAX_BRIDGE_REQUESTS) return;
    const result = request.safeParse(data);
    if (!result.success) return;
    const message = result.data;
    requests++;
    const { id, type } = message;
    const protocol = message.harbor ? { harbor: 1 } : { agentenv: 1 };
    const reply = (payload: Record<string, unknown>, transfer: Transferable[] = []) => {
      if (!signal?.aborted) postMessage({ ...protocol, id, type, ...payload }, transfer);
    };
    if (message.type === 'hello') return reply({ ok: true });
    if (message.type === 'list_files')
      return reply({ ok: true, files: files.map(({ path, contentType }) => ({ path, contentType })) });
    if (message.type === 'getDraftValues') {
      if (reviewDraft) reply({ ok: true, values: reviewDraft.getDraftValues() });
      return;
    }
    if (message.type === 'setDraftValues') {
      if (!reviewDraft) return;
      if (reviewDraft.draftRevision === 0) return reply({ ok: false, error: 'The saved draft is still loading' });
      try {
        const json = JSON.stringify(message.values);
        if (new TextEncoder().encode(json).byteLength > MAX_DRAFT_VALUE_BYTES)
          return reply({ ok: false, error: 'Draft values exceed 512 KiB' });
        const { valid, errors } = reviewDraft.onSetDraftValues(JSON.parse(json));
        return reply({ ok: true, valid, errors });
      } catch {
        return reply({ ok: false, error: 'Invalid draft values' });
      }
    }

    const path = resolveBridgePath(message.path, pageDir);
    const file = path && byPath.get(path);
    if (!file || !file.objectUrl) return reply({ ok: false, error: 'File unavailable' });
    if (active >= MAX_CONCURRENT_READS || !remaining) return reply({ ok: false, error: 'Read limit exceeded' });
    active++;
    try {
      const bytes = await read(file.objectUrl);
      reply({ ok: true, path, contentType: file.contentType, bytes }, [bytes]);
    } catch {
      reply({ ok: false, error: 'Could not read file within the preview limits' });
    } finally {
      active--;
    }
  };
}
