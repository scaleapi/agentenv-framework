/** A run's stored result as the explorer's API gives it (`result_line`): the line `agent-env run`, `task run` and
 * `eval run` print for it, its colour, its result, and its headline's score when the headline decided it. */
export interface ResultLine {
  text: string;
  color: string;
  result: string;
  score: number | null;
}

/** The run's stored result line, or null for a run that kept none (still running, or recorded before results were). */
export function resultLineOf(
  inst: Record<string, unknown> | null | undefined,
): ResultLine | null {
  const line = inst?.result_line as ResultLine | null | undefined;
  return line && typeof line.text === 'string' ? line : null;
}

const COLOR_CLASSES: Record<string, string> = {
  green: 'text-green-500',
  yellow: 'text-yellow-500',
  red: 'text-red-500',
};

/** The text colour class for a line's colour, muted for one the CLI doesn't use. */
export function resultColorClass(line: ResultLine): string {
  return COLOR_CLASSES[line.color] ?? 'text-[var(--muted-foreground)]';
}
