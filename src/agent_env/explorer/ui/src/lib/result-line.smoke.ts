/**
 * Smoke test for resultLineOf and resultColorClass — a run shows the line the CLI prints for its stored result.
 *
 * Runner: plain TS, throws on assertion failure. From this package:
 *   npx tsx src/lib/result-line.smoke.ts
 */
import { resultColorClass, resultLineOf } from './result-line';

function assert(cond: unknown, msg: string): void {
  if (!cond) {
    console.error(`✗ ${msg}`);
    throw new Error(msg);
  }
  console.log(`✓ ${msg}`);
}

function main(): void {
  // The shape routers/runs.py's _instance_view writes (task/result_line.py's shown).
  const below = {
    result_line: {
      text: 'below threshold (check: 0, needs 1); failed: says goodbye',
      color: 'yellow',
      result: 'below_threshold',
      score: 0,
    },
  };
  const line = resultLineOf(below);
  assert(
    line?.text === below.result_line.text && line.score === 0,
    "a run's line and headline score are read as the API gives them",
  );
  assert(line !== null && resultColorClass(line) === 'text-yellow-500', 'its colour is the CLI one');
  assert(
    resultLineOf({ result_line: null }) === null && resultLineOf({}) === null,
    'a run that kept no result has no line',
  );
  assert(
    resultColorClass({ text: 'x', color: 'blue', result: 'x', score: null }) ===
      'text-[var(--muted-foreground)]',
    "a colour the CLI doesn't use is muted",
  );
}

main();
