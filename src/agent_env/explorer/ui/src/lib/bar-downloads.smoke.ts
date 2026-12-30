/**
 * Smoke test for the task-instance bar download list.
 *
 * Runner: plain TS, exits non-zero on assertion failure. From this package:
 *   npx tsx src/lib/bar-downloads.smoke.ts
 *
 * `.smoke.ts`, not `.test.ts`, matching the sibling smoke files in this
 * directory. The package has no Jest config and `test` is a no-op, so there is
 * no runner a `.test.ts` file would be picked up by.
 */
import { isDeepStrictEqual } from 'node:util';

import {
  MAX_INLINE_BAR_DOWNLOADS,
  barDownloadFileCount,
  buildBarDownloads,
  shouldCollapseBarDownloads,
} from './bar-downloads';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

function main(): void {
  // A single-step run keeps the bare "Trajectory" label it had before
  // multi-trajectory support.
  {
    const downloads = buildBarDownloads(
      [{ agent_trajectory_s3_uri: 'obj://t/one', step_id: 'run-solver' }],
    );
    assert(downloads.length === 1, 'single trajectory yields one download');
    assert(
      downloads[0]?.label === 'Trajectory',
      'single trajectory drops the step-name suffix',
    );
    assert(downloads[0]?.objectUrl === 'obj://t/one', 'carries the trajectory URL');
    assert(
      !shouldCollapseBarDownloads(downloads.length),
      'one download stays inline',
    );
  }

  // Multi-step: label by step_id, fall back to prompt_id, then position.
  {
    const downloads = buildBarDownloads(
      [
        { agent_trajectory_s3_uri: 'obj://t/1', step_id: 'prepare-repo' },
        { agent_trajectory_s3_uri: 'obj://t/2', prompt_id: 'legacy-prompt' },
        { agent_trajectory_s3_uri: 'obj://t/3' },
      ],
    );
    assert(
      downloads.map(d => d.label).join(',') ===
        'prepare-repo,legacy-prompt,Trajectory 3',
      'labels prefer step_id, then prompt_id, then position',
    );
    assert(
      downloads.map(d => d.key).join(',') === 'obj://t/1,obj://t/2,obj://t/3',
      'keys are the trajectory URIs',
    );
  }

  // A null prompt_id (the shape TaskStepRef allows) must not become the label.
  {
    const [only] = buildBarDownloads(
      [
        { agent_trajectory_s3_uri: 'obj://t/a', prompt_id: null },
        { agent_trajectory_s3_uri: 'obj://t/b', prompt_id: null },
      ],
    );
    assert(only?.label === 'Trajectory 1', 'null prompt_id falls back to position');
  }

  // Prompt responses with no trajectory URI have nothing to download.
  {
    const downloads = buildBarDownloads(
      [
        { step_id: 'no-trajectory' },
        { agent_trajectory_s3_uri: 'obj://t/only', step_id: 'has-one' },
      ],
    );
    assert(downloads.length === 1, 'drops responses without a trajectory URI');
    assert(
      downloads[0]?.label === 'Trajectory',
      'the remaining single trajectory is treated as single',
    );
  }

  // The model lands in the tooltip, not the label — the bar is narrow.
  {
    const [entry] = buildBarDownloads(
      [
        { agent_trajectory_s3_uri: 'obj://t/1', step_id: 'a', model: 'opus-4.8' },
        { agent_trajectory_s3_uri: 'obj://t/2', step_id: 'b' },
      ],
    );
    assert(entry?.label === 'a', 'model is kept out of the label');
    assert(
      entry?.title === 'Download a (opus-4.8)',
      'model is shown in the tooltip',
    );
  }

  // A run with no downloads at all renders an empty bar, not a dropdown.
  {
    const downloads = buildBarDownloads([]);
    assert(downloads.length === 0, 'no responses yields no downloads');
    assert(!shouldCollapseBarDownloads(0), 'empty set does not collapse');
  }

  // The threshold itself: collapse strictly above MAX_INLINE_BAR_DOWNLOADS.
  {
    assert(
      !shouldCollapseBarDownloads(MAX_INLINE_BAR_DOWNLOADS),
      'exactly the inline limit stays inline',
    );
    assert(
      shouldCollapseBarDownloads(MAX_INLINE_BAR_DOWNLOADS + 1),
      'one over the inline limit collapses',
    );
  }

  // A task with many steps.
  {
    const many = Array.from({ length: 12 }, (_, i) => ({
      agent_trajectory_s3_uri: `obj://bucket/${i}`,
      step_id: `step-${i}`,
    }));
    const downloads = buildBarDownloads(many);
    assert(downloads.length === 12, 'all 12 trajectories kept');
    assert(
      shouldCollapseBarDownloads(downloads.length),
      'a many-step task collapses into a dropdown',
    );
    assert(
      new Set(downloads.map(d => d.key)).size === downloads.length,
      'keys are unique across the collapsed list',
    );
  }

  // Trajectories recorded under the object-store name are listed the same way.
  {
    const downloads = buildBarDownloads(
      [
        { agent_trajectory_object_url: 'obj://t/1', step_id: 'a' },
        { agent_trajectory_s3_uri: 'obj://t/2', step_id: 'b' },
        { agent_trajectory_s3_uri: null, agent_trajectory_object_url: 'obj://t/3', step_id: 'c' },
      ],
    );
    assert(
      downloads.map(d => d.objectUrl).join(',') === 'obj://t/1,obj://t/2,obj://t/3',
      'a trajectory under either key is downloadable',
    );
  }

  // A single trajectory keeps its plain entry: no turn in the label, no turn picker.
  {
    const [only] = buildBarDownloads(
      [{ agent_trajectory_s3_uri: 'obj://t/one', target_agent_per_turn_trajectory_s3_uris: ['obj://t/one'], model: 'm' }],
    );
    assert(
      isDeepStrictEqual(only, {
        key: 'obj://t/one',
        label: 'Trajectory',
        title: 'Download Trajectory (m)',
        objectUrl: 'obj://t/one',
      }),
      'a one-turn response is the same entry as a response with no per-turn list',
    );
  }

  // An always_on step: one entry for the run. Its button downloads the last wake, the picker every wake.
  {
    const downloads = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://w/3',
          target_agent_per_turn_trajectory_s3_uris: ['obj://w/1', null, 'obj://w/3'],
          step_id: 'week',
          model: 'm',
        },
      ],
    );
    assert(downloads.length === 1, 'an always_on run of several wakes is one entry');
    const [run] = downloads;
    assert(
      run?.label === 'Trajectory (turn 3 of 3)' && run.objectUrl === 'obj://w/3',
      'its button downloads the last wake, its label naming that turn',
    );
    assert(run?.title === 'Download Trajectory, turn 3 of 3 (m)', 'the tooltip names the turn and the model');
    assert(
      run?.turnPicker?.turns.map(t => `${t.label}=${t.objectUrl}`).join('|') ===
        'turn 1 of 3=obj://w/1|turn 3 of 3=obj://w/3',
      'the turn picker lists every wake that stored a trajectory, in wake order',
    );
    assert(run?.turnPicker?.label === 'Trajectory (3 turns)', 'the picker counts the run\'s turns');
  }

  // An always_on run whose turns name their wake: its per-turn list holds wake 1's nudge beside the wakes, so its
  // second turn is that nudge, not wake 2. Each wake is labelled by its wake, the nudge as a nudge.
  {
    const records = [
      { format: 'shots/1', atif: null, wake: 1, nudge: false },
      { format: 'shots/1', atif: null, wake: 1, nudge: true },
      { format: 'shots/1', atif: null, wake: 2, nudge: false },
      { format: 'shots/1', atif: null, wake: 3, nudge: false },
    ];
    const [run] = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://w/3',
          target_agent_per_turn_trajectory_s3_uris: ['obj://w/1', 'obj://w/1n', 'obj://w/2', 'obj://w/3'],
          target_agent_per_turn_trajectories: records,
          step_id: 'week',
          model: 'm',
        },
      ],
    );
    assert(
      run?.label === 'Trajectory (wake 3 of 3)' && run.title === 'Download Trajectory, wake 3 of 3 (m)',
      'an always_on run\'s button names its last wake, not its fourth turn',
    );
    assert(
      run?.turnPicker?.turns.map(t => `${t.label}=${t.objectUrl}`).join('|') ===
        'wake 1 of 3=obj://w/1|nudge after wake 1=obj://w/1n|wake 2 of 3=obj://w/2|wake 3 of 3=obj://w/3',
      'the picker labels each wake by its wake and the nudge as a nudge, so turn 2 is not read as wake 2',
    );
    assert(run?.turnPicker?.label === 'Trajectory (3 wakes)', 'the picker counts the run\'s wakes, not its turns');

    const [nudgedLast] = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://w/1n',
          target_agent_per_turn_trajectory_s3_uris: ['obj://w/1', 'obj://w/1n'],
          target_agent_per_turn_trajectories: records.slice(0, 2),
          step_id: 'week',
        },
      ],
    );
    assert(
      nudgedLast?.label === 'Trajectory (nudge after wake 1)',
      'a run whose last turn was a nudge names it as one',
    );
  }

  // A multi-turn prompt_agent step (a user-sim conversation of 20 turns) beside a single-turn step: two entries, not 21.
  {
    const turns = Array.from({ length: 20 }, (_, i) => `obj://chat/${i + 1}`);
    const downloads = buildBarDownloads(
      [
        { agent_trajectory_object_url: 'obj://t/setup', step_id: 'setup' },
        {
          agent_trajectory_object_url: turns[19],
          target_agent_per_turn_trajectory_object_urls: turns,
          step_id: 'converse',
        },
      ],
    );
    assert(
      downloads.map(d => d.label).join('|') === 'setup|converse (turn 20 of 20)',
      'one entry per prompt response, the conversation labelled by its last turn',
    );
    assert(downloads[0]?.turnPicker === undefined, 'the single-turn step has no turn picker');
    assert(
      isDeepStrictEqual(downloads[1]?.turnPicker?.turns.map(t => t.objectUrl), turns) &&
        downloads[1]?.turnPicker?.turns[0]?.label === 'turn 1 of 20' &&
        downloads[1]?.turnPicker?.turns[0]?.title === 'Download converse, turn 1 of 20',
      'the conversation\'s picker offers every turn, labelled "turn k of n"',
    );
    assert(!shouldCollapseBarDownloads(downloads.length), 'two entries stay inline');
  }

  // A Claude Code atif/1 run's turns share one document: one plain entry, while a step of distinct turns gets a picker.
  {
    const downloads = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://atif/doc',
          target_agent_per_turn_trajectory_s3_uris: ['obj://atif/doc', 'obj://atif/doc', 'obj://atif/doc'],
          step_id: 'copied',
        },
        {
          agent_trajectory_object_url: 'obj://w/2',
          target_agent_per_turn_trajectory_object_urls: ['obj://w/1', 'obj://w/2'],
          step_id: 'week',
        },
      ],
    );
    assert(
      downloads.map(d => `${d.label}:${d.turnPicker ? d.turnPicker.turns.length : 0}`).join('|') ===
        'copied:0|week (turn 2 of 2):2',
      'turns sharing a document give one entry and no picker; distinct turns give a picker',
    );
    assert(new Set(downloads.map(d => d.key)).size === downloads.length, 'keys stay unique');
  }

  // An atif/1 run whose second turn's copy failed, so that turn kept its native trajectory: per-turn [A, B, A]. The
  // button downloads the response's own trajectory, A, which the last turn stored, not the middle turn's B.
  {
    const [run] = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://atif/doc',
          target_agent_per_turn_trajectory_s3_uris: ['obj://atif/doc', 'obj://native/2', 'obj://atif/doc'],
          step_id: 'copied',
          model: 'm',
        },
      ],
    );
    assert(
      run?.objectUrl === 'obj://atif/doc' && run.key === 'obj://atif/doc',
      'a run of [A, B, A] downloads A, the response\'s own trajectory',
    );
    assert(
      run?.label === 'Trajectory (turn 3 of 3)' && run.title === 'Download Trajectory, turn 3 of 3 (m)',
      'its label names the last turn that stored A',
    );
    assert(
      run?.turnPicker?.turns.map(t => `${t.label}=${t.objectUrl}`).join('|') ===
        'turn 2 of 3=obj://native/2|turn 3 of 3=obj://atif/doc',
      'its picker lists every distinct trajectory, A at the same turn as the button names it',
    );
  }

  // A response that records only its per-turn list downloads the last turn that stored one.
  {
    const [run] = buildBarDownloads(
      [{ target_agent_per_turn_trajectory_object_urls: ['obj://w/1', 'obj://w/2', null] }],
    );
    assert(
      run?.objectUrl === 'obj://w/2' && run.label === 'Trajectory (turn 2 of 3)',
      'with no agent_trajectory url, the button falls back to the run\'s last trajectory',
    );
  }

  // A response url the per-turn list lacks can't be placed in a turn, so it isn't called the last turn's.
  {
    const [run] = buildBarDownloads(
      [
        {
          agent_trajectory_s3_uri: 'obj://x/final',
          target_agent_per_turn_trajectory_s3_uris: ['obj://x/1', 'obj://x/2'],
        },
      ],
    );
    assert(
      run?.objectUrl === 'obj://x/final' && run.label === 'Trajectory (last available)',
      'a url outside the per-turn list is labelled "last available"',
    );
  }

  // The collapsed bar's button counts files, not responses: a response with a turn picker is one row of several files.
  {
    const downloads = buildBarDownloads(
      [
        { agent_trajectory_object_url: 'obj://a', step_id: 'a' },
        { agent_trajectory_object_url: 'obj://b', step_id: 'b' },
        {
          agent_trajectory_object_url: 'obj://c/7',
          target_agent_per_turn_trajectory_object_urls: Array.from({ length: 7 }, (_, i) => `obj://c/${i + 1}`),
          step_id: 'c',
        },
        {
          agent_trajectory_object_url: 'obj://atif/doc',
          target_agent_per_turn_trajectory_object_urls: ['obj://atif/doc', 'obj://atif/doc'],
          step_id: 'd',
        },
      ],
    );
    assert(
      downloads.length === 4 && barDownloadFileCount(downloads) === 10,
      'four responses, one of seven turns and one of a shared document, are ten files',
    );
    assert(barDownloadFileCount([]) === 0, 'no downloads, no files');
  }

  if (failures > 0) {
    console.error(`\n${failures} assertion(s) failed`);
    process.exit(1);
  }
  console.log('\nall assertions passed');
}

main();
