/** What a click on a view's submit button records, which the host composes and shows before the click: the verdict,
 *  the comment, every form value (the host-held fields with the script's values over them) and the files edited. */
import { isFieldName, type ValidNode } from './view-schema';

export type DecisionDraft = {
  verdict: string;
  comment: string;
  values: Record<string, unknown>;
  edits: Record<string, string>;
};

/** The field the host records as the decision's comment rather than as a value. */
export const COMMENT_FIELD = 'comment';

/** The script's contributed values, when they are a plain object of named JSON values; else none and why. */
export function scriptValues(raw: unknown): { values: Record<string, unknown>; problem: string | null } {
  if (raw === undefined || raw === null) return { values: {}, problem: null };
  if (typeof raw !== 'object' || Array.isArray(raw))
    return { values: {}, problem: 'the values a view returns must be an object' };
  const bad = Object.keys(raw).filter(k => !isFieldName(k));
  if (bad.length) return { values: {}, problem: `value names ${bad.map(k => JSON.stringify(k)).join(', ')} are not field names` };
  return { values: JSON.parse(JSON.stringify(raw)) as Record<string, unknown>, problem: null };
}

export function composeDecision(
  verdict: string,
  hostValues: Record<string, unknown>,
  fromScript: Record<string, unknown>,
  edits: Record<string, string>,
): DecisionDraft {
  const values: Record<string, unknown> = { ...hostValues, ...fromScript };
  const comment = values[COMMENT_FIELD];
  delete values[COMMENT_FIELD];
  return {
    verdict,
    comment: typeof comment === 'string' ? comment : comment == null ? '' : String(comment),
    values,
    edits: { ...edits },
  };
}

/** The verdicts the tree's submit buttons record, in the order drawn. */
export function submitVerdicts(tree: ValidNode | null): string[] {
  const out: string[] = [];
  const walk = (node: ValidNode) => {
    if (node.type === 'button' && typeof node.props.submit === 'string' && !out.includes(node.props.submit))
      out.push(node.props.submit);
    node.children.forEach(walk);
    node.rows?.forEach(row => row.forEach(cell => typeof cell !== 'string' && walk(cell)));
  };
  if (tree) walk(tree);
  return out;
}

export type SummaryLine = { label: string; value: string };

/** The lines the host draws under a review's view: one per verdict choice, the comment, each value, each edited file. */
export function decisionSummary(draft: Omit<DecisionDraft, 'verdict'>, verdicts: string[]): SummaryLine[] {
  const show = (v: unknown) => (typeof v === 'string' ? v : JSON.stringify(v));
  return [
    { label: 'verdict', value: verdicts.length ? verdicts.join(' or ') : 'no verdict button is drawn' },
    { label: COMMENT_FIELD, value: draft.comment || '(none)' },
    ...Object.entries(draft.values)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, v]) => ({ label: `value ${k}`, value: show(v) })),
    ...Object.entries(draft.edits)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([path, text]) => ({ label: `edit ${path}`, value: `${text.length} characters` })),
  ];
}
