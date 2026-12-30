/**
 * Smoke test for reading a prompt response's trajectory URLs under either key.
 *
 * Runner: plain TS, exits non-zero on assertion failure. From this package:
 *   npx tsx src/lib/trajectory-url.smoke.ts
 */
import { isDeepStrictEqual } from 'node:util';

import {
  perTurnTrajectoryUrls,
  runTrajectoryUrls,
  sectionTurnLabel,
  trajectorySections,
  trajectoryUrl,
} from './trajectory-url';

let failures = 0;
function assert(cond: unknown, msg: string): void {
  if (cond) {
    console.log(`✓ ${msg}`);
  } else {
    failures += 1;
    console.error(`✗ ${msg}`);
  }
}

const TURNS = ['obj://t/1.json', null, 'obj://t/2.json'];

function main(): void {
  {
    const legacy = {
      agent_trajectory_s3_uri: 'obj://t/2.json',
      target_agent_per_turn_trajectory_s3_uris: TURNS,
    };
    const neutral = {
      agent_trajectory_object_url: 'obj://t/2.json',
      target_agent_per_turn_trajectory_object_urls: TURNS,
    };
    for (const [name, pr] of [
      ['legacy', legacy],
      ['neutral', neutral],
    ] as const) {
      assert(
        trajectoryUrl(pr) === 'obj://t/2.json',
        `${name} keys: the trajectory URL`,
      );
      assert(
        isDeepStrictEqual(perTurnTrajectoryUrls(pr), TURNS),
        `${name} keys: the per-turn URLs, a failed turn kept as null`,
      );
    }
  }

  // The S3-named key wins while both are written: only a raw-doc writer that knows nothing else makes them differ.
  {
    const pr = {
      agent_trajectory_s3_uri: 'obj://t/new.json',
      agent_trajectory_object_url: 'obj://t/stale.json',
      target_agent_per_turn_trajectory_s3_uris: [],
      target_agent_per_turn_trajectory_object_urls: ['obj://t/stale.json'],
    };
    assert(
      trajectoryUrl(pr) === 'obj://t/new.json',
      'the S3-named trajectory URL wins',
    );
    assert(
      perTurnTrajectoryUrls(pr)?.length === 0,
      'an empty S3-named per-turn list wins',
    );
  }

  {
    const pr = {
      agent_trajectory_s3_uri: null,
      agent_trajectory_object_url: 'obj://t/2.json',
    };
    assert(
      trajectoryUrl(pr) === 'obj://t/2.json',
      'a null S3-named key falls through',
    );
    assert(trajectoryUrl({}) === undefined, 'no key: no trajectory');
    assert(perTurnTrajectoryUrls({}) === undefined, 'no key: no per-turn list');
    assert(
      trajectoryUrl({ agent_trajectory_object_url: 42 }) === undefined,
      'a non-string URL is ignored',
    );
  }

  // The whole run, not its last turn: an always_on step's agent_trajectory_s3_uri is its last wake alone.
  {
    const run = runTrajectoryUrls({
      agent_trajectory_s3_uri: 'obj://w/4.json',
      target_agent_per_turn_trajectory_s3_uris: [
        'obj://w/1.json',
        null,
        'obj://w/3.json',
        'obj://w/4.json',
      ],
    });
    assert(
      isDeepStrictEqual(run, [
        { url: 'obj://w/1.json', turn: 1, turns: 4 },
        { url: 'obj://w/3.json', turn: 3, turns: 4 },
        { url: 'obj://w/4.json', turn: 4, turns: 4 },
      ]),
      'every wake in wake order, each with its turn, the failed one left out',
    );
    const atif = runTrajectoryUrls({
      agent_trajectory_object_url: 'obj://atif/doc.json',
      target_agent_per_turn_trajectory_object_urls: Array(3).fill('obj://atif/doc.json'),
    });
    assert(
      atif.length === 1 && atif[0]?.url === 'obj://atif/doc.json',
      'turns sharing one document read it once',
    );
    assert(
      isDeepStrictEqual(runTrajectoryUrls({ agent_trajectory_s3_uri: 'obj://one.json' }), [{ url: 'obj://one.json' }]),
      'a response with no per-turn list has its one trajectory',
    );
    assert(runTrajectoryUrls({}).length === 0, 'no key: no trajectories');
  }

  // An atif/1 run whose second turn's copy failed stores [A, B, A]. A is rewritten each turn, so it holds the last
  // turn's copy: it is turn 3's, placed and labelled there, as the bar's button names it and core's
  // `distinct_trajectory_object_urls` lists it.
  {
    const run = runTrajectoryUrls({
      agent_trajectory_object_url: 'obj://atif/doc.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://atif/doc.json', 'obj://native/2.json', 'obj://atif/doc.json'],
    });
    assert(
      isDeepStrictEqual(run, [
        { url: 'obj://native/2.json', turn: 2, turns: 3 },
        { url: 'obj://atif/doc.json', turn: 3, turns: 3 },
      ]),
      'a document several turns stored is the last such turn\'s, in turn order',
    );
  }

  // The trajectory viewer's sections: one per distinct trajectory, so a document several turns share is shown once,
  // holding every turn that stored it (each turn's trigger strip); a response url the list lacks is still shown.
  {
    const shared = trajectorySections({
      agent_trajectory_object_url: 'obj://atif/doc.json',
      target_agent_per_turn_trajectory_object_urls: Array(3).fill('obj://atif/doc.json'),
    });
    assert(
      isDeepStrictEqual(shared, [{ url: 'obj://atif/doc.json', turn: 3, turns: 3, turnIndexes: [0, 1, 2] }]),
      'turns sharing one document are one section holding all three turns, not three copies of it',
    );
    const mixed = trajectorySections({
      agent_trajectory_object_url: 'obj://atif/doc.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://atif/doc.json', 'obj://native/2.json', 'obj://atif/doc.json'],
    });
    assert(
      isDeepStrictEqual(mixed.map(s => [s.url, s.turn, s.turnIndexes]), [
        ['obj://native/2.json', 2, [1]],
        ['obj://atif/doc.json', 3, [0, 2]],
      ]),
      'a run of [A, B, A] is two sections, A at its last turn with both of its turns',
    );
    const lacking = trajectorySections({
      agent_trajectory_s3_uri: 'obj://x/final.json',
      target_agent_per_turn_trajectory_s3_uris: ['obj://x/1.json'],
    });
    assert(
      isDeepStrictEqual(lacking, [
        { url: 'obj://x/1.json', turn: 1, turns: 1, turnIndexes: [0] },
        { url: 'obj://x/final.json', turnIndexes: [] },
      ]),
      'a response url the per-turn list lacks is a section too, with no turn',
    );
    assert(
      isDeepStrictEqual(trajectorySections({ agent_trajectory_s3_uri: 'obj://one.json' }), [
        { url: 'obj://one.json', turnIndexes: [] },
      ]),
      'a response with no per-turn list is one section with no turn',
    );
  }

  // A multi-turn prompt_agent step (a user-sim conversation): agent_trajectory_object_url is its last turn alone.
  {
    const run = runTrajectoryUrls({
      agent_trajectory_object_url: 'obj://chat/3.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://chat/1.json', 'obj://chat/2.json', 'obj://chat/3.json'],
    });
    assert(
      run.map(r => `${r.turn}/${r.turns}=${r.url}`).join('|') ===
        '1/3=obj://chat/1.json|2/3=obj://chat/2.json|3/3=obj://chat/3.json',
      'every turn of the conversation in turn order, the last not repeated',
    );
  }

  // An always_on step's turns name their wake: a nudge sits beside the wakes in the per-turn list, so turn 2 is wake
  // 1's nudge; a turn whose upload failed still counts its wake. A run recorded before turns named their wake reads
  // by turn alone.
  {
    const run = runTrajectoryUrls({
      agent_trajectory_object_url: 'obj://w/2.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://w/1.json', 'obj://w/1n.json', null, 'obj://w/2.json'],
      target_agent_per_turn_trajectories: [
        { format: null, atif: null, wake: 1, nudge: false },
        { format: null, atif: null, wake: 1, nudge: true },
        { format: null, atif: null, wake: 2, nudge: false },
        { format: null, atif: null, wake: 3, nudge: false },
      ],
    });
    assert(
      run.map(r => `${r.turn}:${r.wake}/${r.wakes}${r.nudge ? ' nudge' : ''}`).join('|') ===
        '1:1/3|2:1/3 nudge|4:3/3',
      'each turn carries its wake and the run\'s wake count, a nudge marked',
    );
    assert(
      runTrajectoryUrls({
        target_agent_per_turn_trajectory_object_urls: ['obj://w/1.json'],
        target_agent_per_turn_trajectories: [{ format: null, atif: null }],
      })[0]?.wake === undefined,
      'a turn whose record names no wake has none',
    );
  }

  // The viewer names a section's turn as the bar does: an always_on run's turns by their wake, a nudge as a nudge (turn
  // 2 is wake 1's nudge, not wake 2), and a step whose records name no wake by turn. A response of one section names
  // no turn.
  {
    const wakeRun = {
      agent_trajectory_object_url: 'obj://w/3.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://w/1.json', 'obj://w/1n.json', 'obj://w/2.json', 'obj://w/3.json'],
      target_agent_per_turn_trajectories: [
        { format: null, atif: null, wake: 1, nudge: false },
        { format: null, atif: null, wake: 1, nudge: true },
        { format: null, atif: null, wake: 2, nudge: false },
        { format: null, atif: null, wake: 3, nudge: false },
      ],
    };
    const sections = trajectorySections(wakeRun);
    assert(
      isDeepStrictEqual(sections.map(s => sectionTurnLabel(s, sections.length)), [
        'wake 1 of 3',
        'nudge after wake 1',
        'wake 2 of 3',
        'wake 3 of 3',
      ]),
      'the viewer labels an always_on run\'s sections by wake, the nudge as a nudge',
    );
    const chat = trajectorySections({
      agent_trajectory_object_url: 'obj://c/2.json',
      target_agent_per_turn_trajectory_object_urls: ['obj://c/1.json', 'obj://c/2.json'],
    });
    assert(
      isDeepStrictEqual(chat.map(s => sectionTurnLabel(s, chat.length)), ['turn 1 of 2', 'turn 2 of 2']),
      'the viewer labels a step whose turns name no wake by turn',
    );
    const [shared] = trajectorySections({
      agent_trajectory_object_url: 'obj://atif/doc.json',
      target_agent_per_turn_trajectory_object_urls: Array(3).fill('obj://atif/doc.json'),
    });
    assert(shared !== undefined && sectionTurnLabel(shared, 1) === undefined, 'a response of one section names no turn');
  }

  if (failures > 0) {
    console.error(`\n${failures} assertion(s) failed`);
    process.exit(1);
  }
  console.log('\nall assertions passed');
}

main();
