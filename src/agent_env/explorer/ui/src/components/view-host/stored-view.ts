/** A stored view read by its reference, as the explorer's views route resolves it: a bare id at its latest version, or
 *  `id:version`. */
import { useEffect, useState } from 'react';
import { BACKEND_URL, apiFetch } from '../shared';
import { parseViewDocument, type ViewDocument } from '../../lib/view-schema';
import type { ViewIdentity } from './view-host';

export type StoredView =
  | { state: 'loading' }
  | { state: 'error'; error: string }
  | { state: 'ready'; document: ViewDocument; identity: ViewIdentity };

type ViewResponse = { id: string; version: number; document: unknown };

export async function fetchStoredView(ref: string): Promise<StoredView> {
  const res = await apiFetch(`${BACKEND_URL}/api/v1/views/${encodeURIComponent(ref)}`);
  if (!res.ok) {
    const detail = await res
      .json()
      .then((b: { detail?: unknown }) => (typeof b.detail === 'string' ? b.detail : ''))
      .catch(() => '');
    return { state: 'error', error: `view ${ref} could not be read (HTTP ${res.status}${detail ? `: ${detail}` : ''})` };
  }
  const body = (await res.json()) as ViewResponse;
  const parsed = parseViewDocument(body.document);
  if (!parsed.ok) return { state: 'error', error: `view ${ref} is not a valid view document: ${parsed.error}` };
  return {
    state: 'ready',
    document: parsed.document,
    identity: { ref, id: body.id, version: body.version, source: 'stored' },
  };
}

export function useStoredView(ref: string | null): StoredView | null {
  const [view, setView] = useState<StoredView | null>(ref ? { state: 'loading' } : null);
  useEffect(() => {
    if (!ref) {
      setView(null);
      return;
    }
    let cancelled = false;
    setView({ state: 'loading' });
    fetchStoredView(ref)
      .then(v => !cancelled && setView(v))
      .catch(e => !cancelled && setView({ state: 'error', error: e instanceof Error ? e.message : String(e) }));
    return () => {
      cancelled = true;
    };
  }, [ref]);
  return view;
}
