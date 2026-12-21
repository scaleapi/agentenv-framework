/** The built-in review view, `agentenv/review-default`: what a review that names no view is drawn with. It is an
 *  ordinary `agentenv-view/v1` document with no script, built from the review's packet: the reviewed files with a
 *  comparison to the earlier round, the step's form schema as fields, a comment and one button per verdict. A plugin
 *  can copy what this returns as a starting point for its own view. */
import type { JsonSchema, ReviewPacket } from './review-api';
import { COMMENT_FIELD } from './view-decision';
import { VIEW_FORMAT, isFieldName, type ViewDocument } from './view-schema';

export const REVIEW_DEFAULT_VIEW = 'agentenv/review-default';

type Node = Record<string, unknown>;
export type ReviewField = { name: string; label: string } & (
  | { type: 'choice'; options: string[]; multiple?: boolean }
  | { type: 'input'; kind: 'text' | 'multiline' | 'boolean' | 'number' }
);

const TONES: Record<string, string> = { approve: 'good', reject: 'bad' };
export const verdictTitle = (verdict: string) => verdict.charAt(0).toUpperCase() + verdict.slice(1).replace(/[_-]/g, ' ');
const types = (schema: JsonSchema) => (Array.isArray(schema.type) ? schema.type : schema.type ? [schema.type] : []);

/** The node drawing one form field, or null for a schema this view has no field for. */
export function fieldFor(name: string, schema: JsonSchema): ReviewField | null {
  const label = schema.title ?? name;
  const kinds = types(schema);
  if (Array.isArray(schema.enum) && schema.enum.length)
    return { type: 'choice', name, label, options: schema.enum.map(String) };
  if (kinds.includes('array') && Array.isArray(schema.items?.enum))
    return { type: 'choice', name, label, options: schema.items!.enum!.map(String), multiple: true };
  const { minimum, maximum } = schema;
  if (kinds.includes('integer') && minimum != null && maximum != null &&
      Number.isInteger(minimum) && Number.isInteger(maximum) && minimum >= 0 && maximum <= 10 && maximum >= minimum)
    return { type: 'choice', name, label, options: Array.from({ length: maximum - minimum + 1 }, (_, i) => String(minimum + i)) };
  if (kinds.includes('boolean')) return { type: 'input', name, label, kind: 'boolean' };
  if (kinds.includes('number') || kinds.includes('integer')) return { type: 'input', name, label, kind: 'number' };
  if (kinds.includes('string') || kinds.length === 0)
    return {
      type: 'input',
      name,
      label,
      kind: (schema.maxLength ?? 0) > 200 || schema.format === 'textarea' ? 'multiline' : 'text',
    };
  return null;
}

/** A field value as the schema stores it: a choice of numbers records a number, as the options were drawn as text. */
export function coerceValue(schema: JsonSchema | undefined, value: unknown): unknown {
  if (!schema) return value;
  if (Array.isArray(value) && schema.items?.enum) return value.map(v => coerceValue(schema.items, v));
  if (!Array.isArray(schema.enum)) {
    if (types(schema).includes('integer') && typeof value === 'string' && value.trim() && Number.isInteger(Number(value)))
      return Number(value);
    return value;
  }
  const match = schema.enum.find(option => String(option) === String(value));
  return match === undefined ? value : match;
}

export function reviewFields(form: JsonSchema | null) {
  const properties = form?.properties ?? {};
  const fields: ReviewField[] = [];
  const initialValues: Record<string, unknown> = {};
  const skipped: string[] = [];
  for (const [name, schema] of Object.entries(properties)) {
    const node = isFieldName(name) && name !== COMMENT_FIELD ? fieldFor(name, schema) : null;
    if (!node) {
      skipped.push(name);
      continue;
    }
    fields.push(node);
    if (schema.default !== undefined) initialValues[name] = schema.default;
  }
  return { fields, initialValues, skipped };
}

export function reviewDefaultView(packet: Pick<ReviewPacket, 'label' | 'files' | 'verdicts' | 'form_schema'>): {
  document: ViewDocument;
  initialValues: Record<string, unknown>;
  /** Schema fields the view has no field for, which the page lists. */
  skipped: string[];
} {
  const { fields, initialValues, skipped } = reviewFields(packet.form_schema);
  const children: Node[] = [];
  if (packet.files.length) children.push({ type: 'files', compare: 'previous' });
  children.push({
    type: 'box',
    title: 'Your decision',
    children: [
      ...fields,
      { type: 'input', name: COMMENT_FIELD, label: 'Comment', kind: 'multiline' },
      {
        type: 'stack',
        direction: 'row',
        gap: 2,
        children: packet.verdicts.map(v => ({
          type: 'button',
          label: verdictTitle(v),
          submit: v,
          ...(TONES[v] ? { tone: TONES[v] } : {}),
        })),
      },
    ],
  });
  return {
    document: {
      format: VIEW_FORMAT,
      title: packet.label ?? 'Review',
      inputs: {},
      values: {},
      ui: { type: 'stack', gap: 3, children },
    },
    initialValues,
    skipped,
  };
}
