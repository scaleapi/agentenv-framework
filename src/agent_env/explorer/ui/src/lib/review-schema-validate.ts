import type { JsonSchema } from './review-api';

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);

function matchesType(value: unknown, type: string) {
  switch (type) {
    case 'object': return isObject(value);
    case 'array': return Array.isArray(value);
    case 'integer': return Number.isInteger(value);
    case 'number': return Number.isFinite(value);
    case 'boolean': return typeof value === 'boolean';
    case 'string': return typeof value === 'string';
    case 'null': return value === null;
    default: return false;
  }
}

function equal(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b))
    return a.length === b.length && a.every((item, i) => equal(item, b[i]));
  if (isObject(a) && isObject(b))
    return Object.keys(a).length === Object.keys(b).length &&
      Object.keys(a).every(key => Object.hasOwn(b, key) && equal(a[key], b[key]));
  return false;
}

export function validateFormValues(
  schema: JsonSchema | null | undefined,
  values: Record<string, unknown>,
): string[] {
  const errors: string[] = [];
  function check(rule: JsonSchema, value: unknown, path: string) {
    const label = path || 'Form';
    const field = (name: string) => path ? `${path}.${name}` : name;
    const bounds = (n: number, min?: number, max?: number, unit = '') => {
      if (min != null && n < min) errors.push(`${label} must have at least ${min}${unit}.`);
      if (max != null && n > max) errors.push(`${label} must have at most ${max}${unit}.`);
    };
    if (rule.type) {
      const types = Array.isArray(rule.type) ? rule.type : [rule.type];
      if (!types.some(type => matchesType(value, type))) {
        errors.push(`${label} must be of type ${types.join(' or ')}.`);
        return;
      }
    }
    if (rule.enum && !rule.enum.some(option => equal(value, option)))
      errors.push(`${label} must be one of the allowed choices.`);

    if (typeof value === 'number') {
      if (rule.minimum != null && value < rule.minimum) errors.push(`${label} must be at least ${rule.minimum}.`);
      if (rule.maximum != null && value > rule.maximum) errors.push(`${label} must be at most ${rule.maximum}.`);
    } else if (typeof value === 'string') {
      bounds(Array.from(value).length, rule.minLength, rule.maxLength, ' characters');
    } else if (Array.isArray(value)) {
      bounds(value.length, rule.minItems, rule.maxItems, ' items');
      const items = rule.items;
      if (items) value.forEach((item, i) => check(items, item, `${path}[${i}]`));
    } else if (isObject(value)) {
      bounds(Object.keys(value).length, rule.minProperties, rule.maxProperties, ' entries');
      for (const key of rule.required ?? []) {
        if (!Object.hasOwn(value, key)) errors.push(`${field(key)} is required.`);
      }
      const properties = rule.properties ?? {};
      for (const [key, child] of Object.entries(value)) {
        const childRule = Object.hasOwn(properties, key) ? properties[key] : rule.additionalProperties;
        if (childRule === false) errors.push(`${field(key)} is not allowed.`);
        else if (childRule && childRule !== true) check(childRule, child, field(key));
      }
    }
  }
  if (schema) check(schema, values, '');
  return errors;
}
