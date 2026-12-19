/** A line diff of two texts, for the view host's `diff` primitive and the Files view's comparison with an earlier
 *  round. Longest common subsequence over the lines left once the common start and end are set aside; when what is
 *  left is too large to compare that way, lines are compared in place, and the result says so. */

export const MAX_DIFF_CELLS = 4_000_000;

export type DiffLine = {
  op: 'same' | 'add' | 'remove';
  text: string;
  before?: number;
  after?: number;
};

export type LineDiff = { lines: DiffLine[]; coarse: boolean };

const split = (text: string) => text.replace(/\r\n?/g, '\n').split('\n');

export function diffLines(before: string, after: string): LineDiff {
  const a = split(before);
  const b = split(after);
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA--;
    endB--;
  }

  const lines: DiffLine[] = [];
  const same = (i: number, j: number) =>
    lines.push({ op: 'same', text: a[i]!, before: i + 1, after: j + 1 });
  const remove = (i: number) =>
    lines.push({ op: 'remove', text: a[i]!, before: i + 1 });
  const add = (j: number) => lines.push({ op: 'add', text: b[j]!, after: j + 1 });

  for (let i = 0; i < start; i++) same(i, i);
  const n = endA - start;
  const m = endB - start;
  const coarse = n * m > MAX_DIFF_CELLS;
  if (coarse) {
    for (let k = 0; k < Math.max(n, m); k++) {
      const i = start + k;
      if (k < n && k < m && a[i] === b[i]) same(i, i);
      else {
        if (k < n) remove(i);
        if (k < m) add(i);
      }
    }
  } else {
    // table[i][j]: the longest common subsequence of a[start+i..endA) and b[start+j..endB).
    const width = m + 1;
    const table = new Uint32Array((n + 1) * width);
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        table[i * width + j] =
          a[start + i] === b[start + j]
            ? table[(i + 1) * width + j + 1]! + 1
            : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n || j < m) {
      if (i < n && j < m && a[start + i] === b[start + j]) {
        same(start + i, start + j);
        i++;
        j++;
      } else if (i < n && (j >= m || table[(i + 1) * width + j]! >= table[i * width + j + 1]!)) {
        remove(start + i);
        i++;
      } else {
        add(start + j);
        j++;
      }
    }
  }
  for (let k = 0; k < a.length - endA; k++) same(endA + k, endB + k);
  return { lines, coarse };
}

export function diffStats(diff: LineDiff): { added: number; removed: number } {
  let added = 0;
  let removed = 0;
  for (const line of diff.lines) {
    if (line.op === 'add') added++;
    else if (line.op === 'remove') removed++;
  }
  return { added, removed };
}
