/** Download entries for the task-instance tab bar. Every prompt_agent step with `trajectory_output_prefix`
 *  uploads its own trajectory; the bar exposes one per trajectory (the last/solver step is usually most
 *  interesting). Past MAX_INLINE_BAR_DOWNLOADS the caller collapses them into a dropdown. Built here (not inline) so the row and dropdown share entries/order and the labels are testable. */

/** How many downloads may sit inline in the bar before they collapse. */
export const MAX_INLINE_BAR_DOWNLOADS = 2;

import { type TrajectoryUrlKeys, runTrajectoryUrls } from './trajectory-url';

/** The subset of a prompt-response the bar needs to label a trajectory. */
export interface BarDownloadTrajectory extends TrajectoryUrlKeys {
  step_id?: string;
  prompt_id?: string | null;
  model?: string;
}

export interface BarDownload {
  /** Stable React key. */
  key: string;
  label: string;
  /** Tooltip — spells out the action, and the model for trajectories. */
  title: string;
  objectUrl: string;
}

/** Build the bar's download list from a run's prompt responses.
 *  Trajectories are labelled by step_id, else prompt_id, else "Trajectory N"; a single trajectory gets the bare
 *  "Trajectory". A response of several turns (a multi-turn prompt_agent step, an always_on step's wakes) gives one
 *  entry per turn's trajectory, in turn order, its label naming the turn: its last turn's alone would leave the
 *  earlier turns undownloadable. Entries with no URI are dropped. */
export function buildBarDownloads(
  promptResponses: BarDownloadTrajectory[],
): BarDownload[] {
  const withTrajectory = promptResponses
    .map(pr => ({ pr, runs: runTrajectoryUrls(pr) }))
    .filter(({ runs }) => runs.length > 0);
  const single = withTrajectory.length === 1;

  return withTrajectory.flatMap(({ pr, runs }, i) => {
    const base = single
      ? 'Trajectory'
      : pr.step_id || pr.prompt_id || `Trajectory ${i + 1}`;
    return runs.map(({ url, turn, turns }) => {
      const label =
        runs.length > 1 && turn !== undefined
          ? `${base}, turn ${turn} of ${turns}`
          : base;
      return {
        key: url,
        label,
        title: pr.model ? `Download ${label} (${pr.model})` : `Download ${label}`,
        objectUrl: url,
      };
    });
  });
}

/** Whether the bar should collapse its downloads into a dropdown. */
export function shouldCollapseBarDownloads(count: number): boolean {
  return count > MAX_INLINE_BAR_DOWNLOADS;
}
