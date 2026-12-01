# `mirage` sandbox provider

Runs agent-env sandboxes as [Mirage](https://github.com/strukto-ai/mirage) workspaces. A workspace is a bash-compatible
shell over a virtual filesystem, with RAM at its root and any Mirage mounts (object stores, databases, SaaS apps) beside
it. Each sandbox is a workspace on a Mirage daemon, which this provider drives over its HTTP API. It serves
`deploy_sandbox` steps, and [Steps](#steps) lists what runs in one. A workspace serves no ports, so envs and agents
stay on another provider.

## Set up

### 1. No extra to install

The provider drives the daemon's HTTP API with `httpx`, which agent-env already depends on.

### 2. Start a Mirage daemon

Mirage needs Python 3.12 or later, so give it a venv of its own:

```bash
pip install mirage-ai
python -m uvicorn mirage.server.daemon:app --host 127.0.0.1 --port 8765
```

A daemon that others can reach should take a token
([`MIRAGE_AUTH_MODE=token`](https://docs.mirage.strukto.ai/home/access/http)).

### 3. Configure

```toml
[sandbox.providers.mirage.config]
url = "http://127.0.0.1:8765"
# token = "secret:mirage_token"
```

Then pass `--sandbox mirage`, or set `sandbox_type: "mirage"` on a `deploy_sandbox` step. Keep `[sandbox] default` and
`agent_default` on a provider that serves ports, where envs and agents deploy.

### 4. Run something

```bash
agent-env run hello --sandbox mirage
```

`agent-env -v run …` also logs each workspace as it starts
(`Mirage workspace started: id=… daemon=… memory=…MiB network=… attribution=…`).

## Steps

A Mirage sandbox comes from a `deploy_sandbox` step with `sandbox_mode: "vm"`. Every command a step sends runs in the
workspace's shell, so a step can use Mirage's own commands and whatever programs the Mirage workspace config gives the
workspace, such as `python3` or `docker` on a [machine](https://docs.mirage.strukto.ai/home/setup/machine/overview).

| Step                                                   | On a Mirage sandbox                                                                  |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `load_artifact`, `verify_sandbox`, `collect_artifacts` | Run.                                                                                 |
| `run_code`                                             | Needs `python3` in the workspace; without it, exits 127 (`python3: command not found`). |
| `run_docker_container`                                 | Needs `docker` in the workspace; without it, fails with `docker: command not found`. |
| `run_container_unit_tests_verifier`                    | Runs in a container `run_docker_container` started.                                  |
| `install_agent`, `deploy_agent` with `sandbox_name`    | Can't run: the agent is reached on a port of the sandbox, and a workspace serves none. |
| `deploy_sandbox` with `exposed_ports`                  | Refused: a workspace serves no ports.                                                |

For a step that needs ports, deploy that sandbox, or the agent, on another provider. Each `deploy_sandbox` step picks
its own `sandbox_type`, so one task can hold a Mirage sandbox and another provider's.

## Configuration reference

All keys go under `[sandbox.providers.mirage.config]`. Unknown keys are refused.

| Key         | Default                 | Meaning                                                                                       |
| ----------- | ----------------------- | --------------------------------------------------------------------------------------------- |
| `url`       | `http://127.0.0.1:8765` | The Mirage daemon.                                                                            |
| `token`     | none                    | The daemon's bearer token, as an `env:` or `secret:` reference.                               |
| `workspace` | none                    | A [Mirage workspace config](https://docs.mirage.strukto.ai/home/configuration/workspace) that every sandbox starts from, such as its `mounts` or `env`. It can't set `network`, `max_memory` or the id, which come from each step. |

For example, a read-only S3 bucket at `/data` in every sandbox:

```toml
[sandbox.providers.mirage.config.workspace.mounts."/data"]
vfs = "s3"
mode = "read"
config = { bucket = "datasets", region = "us-east-1", aws_access_key_id = "env:AWS_ACCESS_KEY_ID", aws_secret_access_key = "secret:aws_secret" }
```

## Resources and lifetime

- **Memory:** the step's `memory` is the workspace's `max_memory`. A write past it fails with `Disk quota exceeded`.
- **Ignored requests:** `cpu`, `disk_size_gb` and `timeout` have no Mirage equivalent. `boot_mode` and `env` log a
  warning.
- **Refused requests:** a per-sandbox `image` or `exposed_ports` is refused before anything is created.
- **Lifetime:** a workspace lasts until it is terminated or the daemon stops. A run that crashes leaves its workspace;
  `agent-env task teardown --instance <id>` deletes it.

## Networking

- **Ports:** none, so `tunnel_urls` is empty.
- **Egress:** allow-all, nothing, or an allowlist of hostnames, `*.` wildcards, addresses and ranges, as the workspace's
  `network.allowed_domains`. Mirage holds every connection it opens for the workspace to it, its commands' and its
  mounts' alike; a program on a machine uses that machine's network.
- **Wildcards:** `*.example.com` covers every name under `example.com` but not `example.com` itself.
- **Reconnect:** `get_sandbox` restores the workspace. Its `network_policy` reads `None`, since the daemon doesn't
  report it; the workspace keeps enforcing it.

## Cleanup

- A workspace whose setup fails, or whose create is cancelled, after the daemon made it is deleted.
- `terminate` is idempotent: a workspace that is already gone is not an error.

## Things to know

- **The shell is Mirage's:** bash-compatible, with coreutils, `curl`, `jq`, `tar` and more, plus what the Mirage
  workspace config adds.
- **Each command runs in a session of its own,** from `/`, so a `cd` or `export` doesn't carry over. There are no
  users, so the `sudo` agent-env prefixes is dropped.
- **No output caps:** Mirage's defaults (2,000 lines for `cat`, `head` and the like, 600 s a line) are lifted;
  `workspace.command_limits` sets caps of your own.
- **Lost connections:** a command whose answer is lost returns exit code -1. `exec_script` retries idempotent scripts
  on -1 only.
- **Files** go through the daemon's file API in 2 MiB pieces, so a secret never enters a command line. `/tmp` is made in
  each workspace for staging.

## Testing

`tst/integration/providers/sandbox_providers/mirage_sandbox_smoke_test.py` runs against a real daemon when one answers
`/v1/health` at the provider's `url`. Otherwise it skips with `agentenv-capability-missing: remote_sandbox`. The unit
tests are `tst/unit/providers/sandbox_providers/mirage_sandbox_provider_test.py` and `mirage_sandbox_test.py`, and run
offline against an in-memory daemon behind `httpx.MockTransport`.
