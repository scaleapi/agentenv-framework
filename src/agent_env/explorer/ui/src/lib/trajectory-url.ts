/** A prompt response's trajectory URLs. Core writes each under an object-store name beside its S3-named key, and
 *  instances recorded before that carry only the S3-named one. Read the S3-named key first while both are written
 *  (a raw-doc writer that knows only it leaves the other stale), falling through to the other when it is null or
 *  missing — the order core's `read_dual_keyed` reads them in. */
export interface TrajectoryUrlKeys {
  agent_trajectory_s3_uri?: unknown;
  agent_trajectory_object_url?: unknown;
  target_agent_per_turn_trajectory_s3_uris?: unknown;
  target_agent_per_turn_trajectory_object_urls?: unknown;
  /** Each turn's record, beside the per-turn urls; an always_on step's says which wake the turn is part of. */
  target_agent_per_turn_trajectories?: unknown;
}

/** The response's last available trajectory, if it has one: its last turn's, or the latest earlier turn's when the
 *  last turn's upload failed. On an always_on step that is one wake alone: `runTrajectoryUrls` reads the whole run. */
export function trajectoryUrl(
  pr: TrajectoryUrlKeys | null | undefined,
): string | undefined {
  const url = pr?.agent_trajectory_s3_uri ?? pr?.agent_trajectory_object_url;
  return typeof url === 'string' && url ? url : undefined;
}

/** One trajectory per turn of a multi-turn response; null for a turn whose upload failed. */
export function perTurnTrajectoryUrls(
  pr: TrajectoryUrlKeys | null | undefined,
): (string | null)[] | undefined {
  const urls =
    pr?.target_agent_per_turn_trajectory_s3_uris ??
    pr?.target_agent_per_turn_trajectory_object_urls;
  return Array.isArray(urls)
    ? urls.map(url => (typeof url === 'string' && url ? url : null))
    : undefined;
}

/** One of a run's trajectories: its url, and the 1-based turn it is the trajectory of among `turns` turns (both
 *  undefined for a response that keeps no per-turn list). An always_on step's turn also has `wake`, the wake it is
 *  part of, among `wakes` (the run's last wake that recorded a turn), and `nudge` for the short turn the step gives a
 *  wake that ended on closing text alone: its per-turn list holds nudges beside the wakes, so turn k needn't be wake k.
 *  A run recorded before turns named their wake has none of the three. */
export interface RunTrajectory {
  url: string;
  turn?: number;
  turns?: number;
  wake?: number;
  wakes?: number;
  nudge?: boolean;
}

/** Turn `index` (0-based) of a per-turn list of `count`: its 1-based turn, and its wake when its record names one. */
function turnAt(
  pr: TrajectoryUrlKeys | null | undefined,
  index: number,
  count: number,
): Omit<RunTrajectory, 'url'> {
  const records = Array.isArray(pr?.target_agent_per_turn_trajectories)
    ? (pr.target_agent_per_turn_trajectories as unknown[])
    : [];
  const wakeOf = (record: unknown): number | undefined => {
    const wake = (record as { wake?: unknown } | null)?.wake;
    return typeof wake === 'number' ? wake : undefined;
  };
  const record = records[index] as { nudge?: unknown } | null | undefined;
  const wake = wakeOf(record);
  if (wake === undefined) return { turn: index + 1, turns: count };
  const wakes = Math.max(...records.map(r => wakeOf(r) ?? 0));
  return { turn: index + 1, turns: count, wake, wakes, nudge: record?.nudge === true };
}

/** Which turn a trajectory is: an always_on step's by its wake, "wake k of n" or "nudge after wake k" (its turns
 *  count nudges too, so turn k needn't be wake k); any other's "turn k of n"; "last available" for a response url the
 *  per-turn list lacks. The download bar and the trajectory viewer both name turns by it. */
export function turnLabel(run: RunTrajectory): string {
  if (run.wake !== undefined) {
    return run.nudge ? `nudge after wake ${run.wake}` : `wake ${run.wake} of ${run.wakes}`;
  }
  return run.turn !== undefined ? `turn ${run.turn} of ${run.turns}` : 'last available';
}

/** Every distinct trajectory of the response, in turn order: the turns that stored none are skipped, a url several
 *  turns stored (an atif/1 run's turns share one document) is listed once, at the last such turn, since the document
 *  is rewritten each turn and so holds that turn's copy; then the last available trajectory's url, with no turn, when
 *  the list lacks it. Core's `PromptResponse.distinct_trajectory_object_urls` reads the same. */
export function runTrajectoryUrls(
  pr: TrajectoryUrlKeys | null | undefined,
): RunTrajectory[] {
  const perTurn = perTurnTrajectoryUrls(pr) ?? [];
  const lastIndex = new Map<string, number>();
  perTurn.forEach((url, index) => {
    if (url) lastIndex.set(url, index);
  });
  const out: RunTrajectory[] = [...lastIndex]
    .sort(([, a], [, b]) => a - b)
    .map(([url, index]) => ({ url, ...turnAt(pr, index, perTurn.length) }));
  const last = trajectoryUrl(pr);
  if (last && !lastIndex.has(last)) out.push({ url: last });
  return out;
}

/** One section of the explorer's trajectory viewer: one of the response's distinct trajectories (`runTrajectoryUrls`)
 *  and `turnIndexes`, the 0-based turns that stored it, in order, whose prompt and trigger strip the section shows.
 *  Turns that share one document are one section holding all of them, so the document is shown once, not once per
 *  turn. A response url the per-turn list lacks is a section with no turns. */
export interface TrajectorySection extends RunTrajectory {
  turnIndexes: number[];
}

/** The viewer's name for a section's turn, as the bar names it (`turnLabel`): an always_on run's by its wake, a nudge
 *  as a nudge. Undefined when the response has one section, so a document its turns share isn't called its last
 *  turn's alone. */
export function sectionTurnLabel(section: RunTrajectory, sectionCount: number): string | undefined {
  return sectionCount > 1 ? turnLabel(section) : undefined;
}

/** The viewer's sections of a response, in turn order. */
export function trajectorySections(
  pr: TrajectoryUrlKeys | null | undefined,
): TrajectorySection[] {
  const perTurn = perTurnTrajectoryUrls(pr) ?? [];
  return runTrajectoryUrls(pr).map(run => ({
    ...run,
    turnIndexes: perTurn.flatMap((url, index) => (url === run.url ? [index] : [])),
  }));
}
