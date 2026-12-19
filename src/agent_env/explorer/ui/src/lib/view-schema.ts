/**
 * The view document (`agentenv-view/v1`) and the validator every tree passes before the view host draws it.
 *
 * The primitive table is `view-primitives.json`, a copy of the framework's own (`agent_env/view/schema.py`) that a
 * Python test keeps equal. Every property is from a closed list; a ref must name a file in the scope of whatever the
 * view draws; a submit button's verdict must be one the review offers. Anything else is refused whole, with a reason,
 * rather than drawn in part.
 */
import { z } from 'zod';
import PRIMITIVE_TABLE from './view-primitives.json';

export const VIEW_FORMAT = 'agentenv-view/v1';
export const MAX_NODES = 5000;
export const MAX_DEPTH = 40;
export const MAX_STRING = 200_000;
export const MAX_PAYLOAD = 64 * 1024;
export const MAX_INPUT_ROWS = 5000;

type Rule = string | (string | number)[];
export const PRIMITIVES = PRIMITIVE_TABLE as Record<string, Record<string, Rule>>;
export type PrimitiveName = keyof typeof PRIMITIVE_TABLE;

export type Cell = string | ValidNode;
export type ValidNode = {
  type: PrimitiveName;
  key?: string;
  props: Record<string, unknown>;
  children: ValidNode[];
  rows?: Cell[][];
};

export type TreeContext = {
  inputs: ReadonlySet<string>;
  scope: ReadonlySet<string>;
  /** The verdicts a submit button may record; null outside a review. */
  verdicts: readonly string[] | null;
};

export class ViewTreeError extends Error {}

const NAME = /^[A-Za-z_][A-Za-z0-9_.-]{0,63}$/;
const VERDICT = /^[a-z][a-z0-9_-]{0,31}$/;
const SCHEME = /^[A-Za-z][A-Za-z0-9+.-]*:/;
const ACTIONS = ['on', 'submit', 'open'] as const;
const own = (o: object, k: string) => Object.prototype.hasOwnProperty.call(o, k);

/** Why `value` can't name a file in a view's scope, or null. Mirrors the framework's `ref_problem`. */
export function refProblem(value: unknown): string | null {
  if (typeof value !== 'string' || !value) return 'must be a relative path';
  if (value.length > 1024 || /[\u0000-\u001f\\]/.test(value))
    return `${JSON.stringify(value.slice(0, 80))} must be a relative path`;
  if (value.startsWith('/') || SCHEME.test(value) || value.includes('//'))
    return `${JSON.stringify(value)} must be a relative path in the view's scope, not an address`;
  if (value.split('/').some(p => p === '' || p === '.' || p === '..'))
    return `${JSON.stringify(value)} must not hold an empty, '.' or '..' segment`;
  return null;
}

const MAX_PLOT_SIZE = 10_000;
export type PlotPoint = [number, number] | { x: number; y: number; label?: string };

function isPointLabel(value: unknown) {
  if (typeof value !== 'string' || value.length > MAX_STRING) return false;
  const label = value.trim();
  const tag = label.search(/<[\/!a-zA-Z]/);
  return !SCHEME.test(label) && !label.startsWith('//') && (tag < 0 || label.indexOf('>', tag) < 0);
}

function isPoint(value: unknown): value is PlotPoint {
  if (Array.isArray(value))
    return value.length === 2 && Number.isFinite(value[0]) && Number.isFinite(value[1]);
  if (!value || typeof value !== 'object') return false;
  const point = value as Record<string, unknown>;
  return own(point, 'x') && own(point, 'y') && Number.isFinite(point.x) && Number.isFinite(point.y) &&
    (!own(point, 'label') || isPointLabel(point.label)) &&
    Object.keys(point).every(key => key === 'x' || key === 'y' || key === 'label');
}

export function isPlotData(rule: 'nums' | 'points', data: unknown): data is number[] | PlotPoint[] {
  if (!Array.isArray(data) || data.length > MAX_PLOT_SIZE) return false;
  for (const item of data) {
    if (rule === 'nums' ? !Number.isFinite(item) : !isPoint(item)) return false;
  }
  return true;
}

const isText = (v: unknown): v is string | number =>
  (typeof v === 'string' && v.length <= MAX_STRING) ||
  (typeof v === 'number' && Number.isFinite(v));

/** The tree `node` as the host draws it; throws ViewTreeError naming the first thing outside the primitive set. */
export function validateTree(node: unknown, ctx: TreeContext): ValidNode {
  let count = 0;
  const fail = (path: string, why: string): never => {
    throw new ViewTreeError(path ? `${path}: ${why}` : why);
  };

  const scoped = (path: string, label: string, ref: unknown) => {
    const why = refProblem(ref);
    if (why) fail(path, `${label} ${why}`);
    if (!ctx.scope.has(ref as string))
      fail(path, `${label} ${JSON.stringify(ref)} is not in this view's scope`);
  };

  const walk = (raw: unknown, path: string, depth: number): ValidNode => {
    if (depth > MAX_DEPTH)
      fail('', `a tree may be no deeper than ${MAX_DEPTH} levels`);
    if (!raw || typeof raw !== 'object' || Array.isArray(raw))
      fail(path, 'a node must be an object with a type');
    const n = raw as Record<string, unknown>;
    if (++count > MAX_NODES)
      fail('', `a tree may hold no more than ${MAX_NODES} nodes`);
    const type = n.type;
    if (typeof type !== 'string' || !own(PRIMITIVES, type))
      fail(path, `unknown primitive ${JSON.stringify(type)}`);
    const spec = PRIMITIVES[type as string]!;
    if (type === 'button' && ACTIONS.filter(a => own(n, a)).length > 1)
      fail(path, 'a button takes at most one of on, submit and open');
    const out: ValidNode = { type: type as PrimitiveName, props: {}, children: [] };
    for (const prop of Object.keys(n)) {
      const value = n[prop];
      if (prop === 'type') continue;
      if (prop === 'key') {
        if (typeof value !== 'string' && !Number.isFinite(value))
          fail(path, `${type}.key must be a string or a finite number`);
        out.key = String(value);
        continue;
      }
      if (!own(spec, prop)) fail(path, `${type} has no property ${JSON.stringify(prop)}`);
      const rule = spec[prop]!;
      const label = `${type}.${prop}`;
      if (Array.isArray(rule)) {
        if (!rule.some(r => r === value)) fail(path, `${label} must be one of ${rule.join(', ')}`);
        out.props[prop] = value;
      } else if (rule === 'str') {
        if (typeof value !== 'string' || value.length > MAX_STRING) fail(path, `${label} must be a string`);
        out.props[prop] = value;
      } else if (rule === 'strs') {
        if (!Array.isArray(value) || !value.every(isText)) fail(path, `${label} must be a list of strings`);
        if (prop === 'children') out.props.value = String(n.value ?? '') + (value as unknown[]).join('');
        else out.props[prop] = (value as unknown[]).map(String);
      } else if (rule === 'num') {
        if (typeof value !== 'number' || !Number.isFinite(value)) fail(path, `${label} must be a number`);
        out.props[prop] = value;
      } else if (rule === 'nums' || rule === 'points') {
        if (!isPlotData(rule, value)) {
          const kind = rule === 'nums' ? 'finite numbers' : 'points with finite coordinates';
          fail(path, `${label} must be a list of at most ${MAX_PLOT_SIZE} ${kind}`);
        }
        out.props[prop] = value;
      } else if (rule === 'bool') {
        if (typeof value !== 'boolean') fail(path, `${label} must be true or false`);
        out.props[prop] = value;
      } else if (rule === 'name') {
        if (typeof value !== 'string' || !NAME.test(value)) fail(path, `${label} must be a field name`);
        out.props[prop] = value;
      } else if (rule === 'event') {
        if (typeof value !== 'string' || !value || value.length > 64) fail(path, `${label} must be an event name`);
        out.props[prop] = value;
      } else if (rule === 'verdict') {
        if (typeof value !== 'string' || !VERDICT.test(value)) fail(path, `${label} must be a verdict`);
        if (ctx.verdicts && !ctx.verdicts.includes(value as string))
          fail(path, `${label} ${JSON.stringify(value)} is not a verdict of this review`);
        out.props[prop] = value;
      } else if (rule === 'input') {
        if (typeof value !== 'string' || !ctx.inputs.has(value))
          fail(path, `${label} ${JSON.stringify(value)} names no declared input`);
        out.props[prop] = value;
      } else if (rule === 'ref') {
        scoped(path, label, value);
        out.props[prop] = value;
      } else if (rule === 'refs') {
        if (!Array.isArray(value)) fail(path, `${label} must be a list of relative paths`);
        for (const ref of value as unknown[]) scoped(path, label, ref);
        out.props[prop] = [...(value as string[])];
      } else if (rule === 'json') {
        let text: string | undefined;
        try {
          text = JSON.stringify(value);
        } catch {
          text = undefined;
        }
        if (text === undefined || text.length > MAX_PAYLOAD) fail(path, `${label} must be at most ${MAX_PAYLOAD} bytes of JSON`);
        out.props[prop] = JSON.parse(text!);
      } else if (rule === 'nodes') {
        if (!Array.isArray(value)) fail(path, `${label} must be a list of nodes`);
        out.children = (value as unknown[]).map((child, i) =>
          isText(child)
            ? countText(String(child))
            : walk(child, `${path ? `${path}.` : ''}children[${i}]`, depth + 1),
        );
      } else if (rule === 'rows') {
        if (!Array.isArray(value)) fail(path, `${label} must be a list of rows`);
        out.rows = (value as unknown[]).map((row, r) => {
          if (!Array.isArray(row)) fail(path, `${label}[${r}] must be a list of cells`);
          return (row as unknown[]).map((c, i): Cell =>
            c === null || c === undefined
              ? ''
              : isText(c) || typeof c === 'boolean'
                ? String(c)
                : walk(c, `${path ? `${path}.` : ''}rows[${r}][${i}]`, depth + 1),
          );
        });
      } else {
        fail(path, `${label} has a rule the host does not know`);
      }
    }
    return out;
  };

  const countText = (value: string): ValidNode => {
    if (++count > MAX_NODES) fail('', `a tree may hold no more than ${MAX_NODES} nodes`);
    return { type: 'text', props: { value }, children: [] };
  };

  return walk(node, '', 0);
}

const relativeRef = z.string().refine(v => refProblem(v) === null, {
  message: 'must be a relative path in scope',
});

export const viewInputSchema = z
  .object({
    ref: relativeRef,
    as: z.enum(['text', 'json', 'jsonl', 'csv', 'bytes']),
    round: z.literal('previous').optional(),
    limit: z.number().int().min(1).max(MAX_INPUT_ROWS).optional(),
  })
  .strict();

export const viewDocumentSchema = z
  .object({
    format: z.literal(VIEW_FORMAT),
    title: z.string().min(1).max(200),
    description: z.string().max(2000).optional(),
    inputs: z.record(z.string().regex(NAME), viewInputSchema).default({}),
    values: z.record(z.string().regex(NAME), z.unknown()).default({}),
    ui: z.unknown().optional(),
    /** As the explorer serves it: the script's source, inlined in place of its file name. */
    script: z.string().max(1024 * 1024).optional(),
  })
  .strict()
  .refine(d => (d.ui === undefined) !== (d.script === undefined), {
    message: 'a view has exactly one of ui and script',
  });

export type ViewInput = z.infer<typeof viewInputSchema>;
export type ViewDocument = z.infer<typeof viewDocumentSchema>;

export function parseViewDocument(
  raw: unknown,
): { ok: true; document: ViewDocument } | { ok: false; error: string } {
  const parsed = viewDocumentSchema.safeParse(raw);
  if (parsed.success) return { ok: true, document: parsed.data };
  return {
    ok: false,
    error: parsed.error.issues
      .map(i => `${i.path.join('.') || 'document'}: ${i.message}`)
      .join('; '),
  };
}

export const isFieldName = (v: string) => NAME.test(v);
