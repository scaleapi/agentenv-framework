import assert from 'node:assert/strict';
import type { JsonSchema } from './review-api';
import { validateFormValues } from './review-schema-validate';
import { verdictTitle } from './review-default-view';

const schema: JsonSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['preferences', 'ratings', 'top_k'],
  properties: {
    preferences: {
      type: 'array', minItems: 3, maxItems: 6,
      items: {
        type: 'object', required: ['winner', 'loser'], additionalProperties: false,
        properties: {
          winner: { type: 'string', minLength: 1, maxLength: 2 },
          loser: { enum: ['a', 'b', 'c', 'd'] },
        },
      },
    },
    ratings: {
      type: 'object', minProperties: 4, maxProperties: 4,
      additionalProperties: { type: 'number', minimum: 0, maximum: 3000 },
    },
    top_k: { type: 'integer', minimum: 1, maximum: 4 },
    tied: { type: ['boolean', 'null'] },
  },
};
const preferences = ['b', 'c', 'd'].map(loser => ({ winner: 'a', loser }));
const ratings = { a: 1850, b: 1520.5, c: 1480, d: 1300 };
const valid = { preferences, ratings, top_k: 2 };
const errors = (updates: Record<string, unknown>) => validateFormValues(schema, { ...valid, ...updates }).join('\n');
assert.deepEqual(validateFormValues(schema, valid), []);
assert.deepEqual(validateFormValues(undefined, valid), []);
assert.equal(errors({ tied: null }), '');
assert.equal(errors({ tied: false }), '');
assert.match(errors({ preferences: preferences.slice(1) }), /preferences.*at least 3/);
assert.match(errors({ preferences: [...preferences, ...preferences, ...preferences] }), /preferences.*at most 6/);
assert.match(errors({ preferences: [{ winner: '', loser: 'x' }] }), /preferences\[0\]\.winner/);
assert.match(errors({ preferences: [{ winner: 'abc' }] }), /preferences\[0\]\.loser.*required/);
assert.match(errors({ preferences: [{ winner: 'abc', loser: 'x' }] }), /preferences\[0\]\.loser/);
assert.match(errors({ ratings: { a: 2 } }), /ratings.*at least 4/);
assert.match(errors({ ratings: { ...ratings, e: 2 } }), /ratings.*at most 4/);
assert.match(errors({ ratings: { ...ratings, d: -1 } }), /ratings.d/);
assert.match(errors({ ratings: { ...ratings, c: 3001 } }), /ratings.c/);
assert.match(errors({ top_k: 1.5 }), /top_k.*integer/);
assert.match(errors({ tied: 1 }), /tied.*boolean/);
assert.match(errors({ extra: 1 }), /extra/);
assert.match(errors({ constructor: 'x' }), /constructor/);
assert.match(validateFormValues(schema, {}).join(' '), /top_k.*required/);
assert.equal(verdictTitle('submit_rankings'), 'Submit rankings');
console.log('All review schema smoke tests passed.');
