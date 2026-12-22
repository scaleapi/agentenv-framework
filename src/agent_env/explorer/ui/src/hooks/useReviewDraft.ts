import { useCallback, useEffect, useRef, useState } from 'react';
import type { JsonSchema, ReviewApi, ReviewDraft, ReviewPacket } from '../lib/review-api';
import { coerceValue } from '../lib/review-default-view';
import { validateFormValues } from '../lib/review-schema-validate';
import { MAX_DRAFT_VALUE_BYTES, type PreviewDraft } from '../lib/preview-bridge';

type Fields = Pick<ReviewDraft, 'values' | 'comment' | 'edits'>;

export function coerceValues(schema: JsonSchema | null, values: Fields['values']) {
  const properties = schema?.properties ?? {};
  return Object.fromEntries(Object.entries(values).map(([key, value]) => [
    key, Object.hasOwn(properties, key) ? coerceValue(properties[key], value) : value,
  ]));
}

/** Mounted once per attempt. Only edits schedule a save, never packet polls or loading a saved draft. */
export function useReviewDraft(api: ReviewApi, packet: ReviewPacket, initialValues: Fields['values'], enabled: boolean) {
  const { instance_id: instance, step_id: step, attempt_epoch: epoch, form_schema: schema } = packet;
  const [draft, setDraft] = useState<Fields>(() => ({ values: coerceValues(schema, initialValues), comment: '', edits: {} }));
  const latest = useRef(draft);
  const [loading, setLoading] = useState(!!api.getDraft && enabled);
  const [status, setStatus] = useState('');
  const timer = useRef<ReturnType<typeof setTimeout>>();
  const pending = useRef<Fields | null>(null);
  const writing = useRef(Promise.resolve());

  useEffect(() => {
    if (!enabled || !loading || !api.getDraft) return;
    let cancelled = false;
    api.getDraft(instance, step).then(saved => {
      if (cancelled || !saved || saved.attempt_epoch !== epoch) return;
      const values = coerceValues(schema, { ...latest.current.values, ...saved.values });
      latest.current = { values, comment: saved.comment, edits: saved.edits };
      setDraft(latest.current);
      setStatus('Draft saved');
    }).catch(() => {
      if (!cancelled) setStatus('Could not load draft');
    }).finally(() => {
      if (!cancelled) setLoading(false);
    });
    return () => { cancelled = true; };
  }, [api, instance, step, epoch, enabled, loading, schema]);

  const flush = useCallback(() => {
    clearTimeout(timer.current);
    const next = pending.current;
    pending.current = null;
    if (next && api.saveDraft) {
      // A slow earlier PUT must finish before the next one starts.
      writing.current = writing.current.then(async () => {
        try {
          const saved = await api.saveDraft?.(instance, step, { ...next, attempt_epoch: epoch });
          if (next === latest.current) setStatus(saved ? 'Draft saved' : 'Could not save draft');
        } catch {
          if (next === latest.current) setStatus('Could not save draft');
        }
      });
    }
    return writing.current;
  }, [api, instance, step, epoch]);

  useEffect(() => {
    window.addEventListener('pagehide', flush);
    return () => {
      window.removeEventListener('pagehide', flush);
      void flush();
    };
  }, [flush]);

  useEffect(() => {
    if (!enabled) {
      clearTimeout(timer.current);
      pending.current = null;
    }
  }, [enabled]);

  function update(change: Partial<Fields>) {
    if (!enabled || loading) return;
    const next = { ...latest.current, ...change };
    if (change.values) next.values = { ...latest.current.values, ...change.values };
    latest.current = next;
    setDraft(next);
    if (!api.saveDraft) return;
    setStatus('Saving draft…');
    clearTimeout(timer.current);
    pending.current = next;
    timer.current = setTimeout(flush, 400);
  }

  const preview: PreviewDraft | undefined = enabled ? {
    draftRevision: loading ? 0 : 1,
    getDraftValues: () => latest.current.values,
    onSetDraftValues(values) {
      const changes = coerceValues(schema, values);
      const next = { ...latest.current.values, ...changes };
      if (new TextEncoder().encode(JSON.stringify(next)).length > MAX_DRAFT_VALUE_BYTES)
        return { valid: false, errors: ['Combined draft values exceed 512 KiB.'] };
      const errors = validateFormValues(schema, next);
      update({ values: changes });
      return { valid: !errors.length, errors };
    },
  } : undefined;

  return { draft, update, preview, flush, loading, status: loading ? 'Loading draft…' : status };
}
