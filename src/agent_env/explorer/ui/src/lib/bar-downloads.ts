/** Download entries for the task-instance tab bar. Every prompt_agent step with `trajectory_output_prefix`
 *  uploads its own trajectory; the bar exposes one entry per prompt response (the last/solver step is usually most
 *  interesting). Past MAX_INLINE_BAR_DOWNLOADS the caller collapses them into a dropdown. Built here (not inline) so the row and dropdown share entries/order and the labels are testable. */

/** How many downloads may sit inline in the bar before they collapse. */
export const MAX_INLINE_BAR_DOWNLOADS = 2;

import { type RunTrajectory, type TrajectoryUrlKeys, runTrajectoryUrls } from './trajectory-url';

/** The subset of a prompt-response the bar needs to label a trajectory. */
export interface BarDownloadTrajectory extends TrajectoryUrlKeys {
  step_id?: string;
  prompt_id?: string | null;
  model?: string;
}

/** One file the bar can download. */
export interface BarDownloadFile {
  /** Stable React key. */
  key: string;
  label: string;
  /** Tooltip — spells out the action, and the model for trajectories. */
  title: string;
  objectUrl: string;
}

/** The turn picker of a response whose turns stored distinct trajectories. */
export interface BarDownloadTurnPicker {
  /** The picker's row in the collapsed dropdown, e.g. "week (7 turns)". */
  label: string;
  /** The picker's tooltip. */
  title: string;
  /** Every turn's trajectory, in turn order, each labelled "turn k of n". */
  turns: BarDownloadFile[];
}

/** One prompt response's entry. Its own file is the response's trajectory, or its last turn's when it has several. */
export interface BarDownload extends BarDownloadFile {
  /** Set only when the response's turns stored several distinct trajectories. */
  turnPicker?: BarDownloadTurnPicker;
}

/** Which turn a trajectory is: "turn k of n", or "last turn" for a last-turn url the per-turn list lacks. */
function turnLabel(run: RunTrajectory): string {
  return run.turn !== undefined ? `turn ${run.turn} of ${run.turns}` : 'last turn';
}

/** Build the bar's download list from a run's prompt responses: one entry per response that has a trajectory.
 *  Trajectories are labelled by step_id, else prompt_id, else "Trajectory N"; a single response gets the bare
 *  "Trajectory". A response whose turns stored several distinct trajectories (a multi-turn prompt_agent step, an
 *  always_on step's wakes) downloads its last turn, its label naming that turn, e.g. "Trajectory (turn 7 of 7)", and
 *  carries a turn picker with every turn's. Turns that share one document (an atif/1 run) are one trajectory, so
 *  that response gets a plain entry. Responses with no URI are dropped. */
export function buildBarDownloads(
  promptResponses: BarDownloadTrajectory[],
): BarDownload[] {
  const withTrajectory = promptResponses
    .map(pr => ({ pr, runs: runTrajectoryUrls(pr) }))
    .filter(({ runs }) => runs.length > 0);
  const single = withTrajectory.length === 1;

  return withTrajectory.map(({ pr, runs }, i) => {
    const name = single
      ? 'Trajectory'
      : pr.step_id || pr.prompt_id || `Trajectory ${i + 1}`;
    const model = pr.model ? ` (${pr.model})` : '';
    const last = runs[runs.length - 1]!;
    if (runs.length === 1) {
      return {
        key: last.url,
        label: name,
        title: `Download ${name}${model}`,
        objectUrl: last.url,
      };
    }
    const turns = runs.map(run => ({
      key: run.url,
      label: turnLabel(run),
      title: `Download ${name}, ${turnLabel(run)}${model}`,
      objectUrl: run.url,
    }));
    return {
      key: last.url,
      label: `${name} (${turnLabel(last)})`,
      title: `Download ${name}, ${turnLabel(last)}${model}`,
      objectUrl: last.url,
      turnPicker: {
        // Several runs means the per-turn list named at least one, so the first run has its turn count.
        label: `${name} (${runs[0]!.turns} ${runs[0]!.turns === 1 ? 'turn' : 'turns'})`,
        title: `Download one turn of ${name}`,
        turns,
      },
    };
  });
}

/** Whether the bar should collapse its downloads into a dropdown. */
export function shouldCollapseBarDownloads(count: number): boolean {
  return count > MAX_INLINE_BAR_DOWNLOADS;
}
