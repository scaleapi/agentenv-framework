# AgentEnv Explorer (UI)

The web UI for the local AgentEnv control plane that `agent-env up` starts: browse environments,
universes, tasks and agents, start runs, and inspect their results, trajectories and triggers.
The user guide is at [www.agentenvframework.com/docs](https://www.agentenvframework.com/docs).

## Develop

With `agent-env up` running, start the dev server from this folder:

```bash
npm ci
npm run dev        # http://localhost:3000
```

The dev server proxies `/api/v1`, `/health` and `/openapi.json` to `http://127.0.0.1:8234`, the
explorer's default address. To point it somewhere else, copy `.env.example` to `.env` and set
`AGENT_ENV_HUB_BACKEND_PROXY_URL`.

## Build

```bash
npm run build:static   # writes out/
```

Every build first bundles the view runtime (`src/view-runtime/worker.ts`, QuickJS with its WebAssembly inlined) into
`public/view-runtime.js`; `npm run build:runtime` does only that and prints its size.

A release ships the built UI in the wheel, so an installed `agent-env up` serves it as is. From a
source checkout, `agent-env up` serves the built UI when `[explorer] static_dir` in
`.agentenv/config.toml` points at `out/`. Checks: `npm run typecheck`, `npm run test:smoke` and
`npm run lint`.

`npm run test:isolation`, after `npm run build:static`, runs the view isolation suite: hostile views, trees and static
HTML in the built explorer in headless Chromium, with canary servers on 127.0.0.1 as ground truth. It starts the
explorer over a scratch store of fixtures with the repository's `.venv` (or the Python `AGENTENV_PYTHON` names) on port
8290 and the canaries on 8291 to 8295, prints one PASS or FAIL line per attempt, and stops everything it started. It
needs Chromium for Playwright: `npx playwright install chromium`.

To check only the five display and input primitives, run `npm run test:isolation -- --primitives` after the
static build. This uses the exported UI and its worker with local test responses for the API. It needs no Python
server. Set `PLAYWRIGHT_CHANNEL=chrome` to use an installed Chrome browser.

The full suite uses real reviews served by the explorer's own review, ask and identity routes: the fixtures
(`tst/browser/view_fixtures.py`) store tasks, runs saved waiting at a review (one of them a second round, after a
first round returned for revision with an edit), and two questions runs ask a person. Its people are signed in by a
cookie, `agentenv-fixture-person`, as a hosted explorer signs in a browser (`CookieIdentity`): `local` and
`another-reviewer` (group `reviewers`), `legal-reviewer` (group `legal`) and `outsider` (no group); a browser with no
cookie is signed out. Its runner (`FixtureRunner`) saves waiting runs and continues one by taking it, failing the first
continue of the `flaky-queue` task.

To look at the demo views by hand, from the repository root:

```bash
.venv/bin/python -m tst.browser.view_fixtures --static src/agent_env/explorer/ui/out --as local
```

then open http://127.0.0.1:8290/universes/demo-accounts and http://127.0.0.1:8290/reviews. `--as` signs in a browser
with no cookie as that person; set the cookie to act as another.
