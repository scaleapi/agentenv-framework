# `boat` sandbox provider

Runs agent-env sandboxes on [boat](https://boat.dev) sandboxes. Each environment and each agent gets its own Ubuntu
VM, with Docker running inside and public HTTPS URLs for its ports. It is a VM provider: agent-env's docker-in-VM
flows run on it unchanged. That covers the gateway's docker-compose, an agent's `docker run`, image loading and
artifact collection.

## Set up

### 1. Install the extra

The boat SDK is an optional extra:

```bash
pip install 'agentenv-framework[boat]'      # or: uv add 'agentenv-framework[boat]'
```

### 2. Get a boat API key

Create a key in the [dashboard](https://boat.dev/dashboard) or with the boat CLI. The `ci` preset creates, runs and
deletes sandboxes:

```bash
boat api-key create agentenv --preset ci
export BOAT_API_KEY=boat_...
```

A run that sets a `network_policy` needs a key with the `network.write` action too, which the `ci` preset does not
hold. Name the actions instead of a preset:

```bash
boat api-key create agentenv --actions sandbox.create,sandbox.read,sandbox.update,sandbox.delete-own,exec,file.read,file.write,host,snapshot.read,network.write
```

Never put the key itself in `config.toml`. The provider reads the key only from its config, never from the process
environment.

### 3. Configure

```toml
[sandbox]
default       = "boat"   # environments and sandboxes
agent_default = "boat"   # agents

[sandbox.providers.boat.config]
api_key = "env:BOAT_API_KEY"   # or "secret:boat_api_key"
```

To keep the local default and use boat per run instead, add only the `[sandbox.providers.boat.config]` table and pass
`--sandbox boat`, or `--env-sandbox boat` / `--agent-sandbox boat` on `agent-env task run`.

### 4. Run something

The bundled `hello` task deploys a sandbox, loads a file into it and checks it, with no model needed:

```bash
agent-env run hello --sandbox boat
```

`agent-env -v run …` also logs each sandbox as it starts
(`boat sandbox started: sandbox_id=… type=… ports=… attribution=…`).

## Configuration reference

All keys go under `[sandbox.providers.boat.config]`. Unknown keys are refused.

| Key        | Default                   | Meaning                                                                          |
| ---------- | ------------------------- | -------------------------------------------------------------------------------- |
| `api_key`  | required                  | The boat API key, as an `env:` or `secret:` reference.                           |
| `api_url`  | `https://boat.dev/api/v1` | The boat API endpoint.                                                           |
| `snapshot` | none                      | Start every sandbox from this saved snapshot instead of boat's image (see below). |

## Faster startup

A sandbox started from boat's image builds or pulls every image an environment or agent needs. Start it from a saved
snapshot of a sandbox that already has them, and it starts with them on its disk:

```bash
boat new                                         # pull or build what your runs need in it
boat snapshot bx_… agentenv-warm                 # save its disk under a name
```

Then set `snapshot = "agentenv-warm"`. A saved snapshot holds the disk, with every tagged Docker image and container
on it, so remove the containers and volumes you do not want in every sandbox before you save. A sandbox from a saved
snapshot can run its images under a network policy that reaches no registry. The key needs `snapshot.read`.

## Resources and lifetime

- **Sizes:** boat has four: `small` (2 vCPU / 4 GiB / 51 GB), `default` (4 / 8 / 51), `large` (8 / 16 / 111) and
  `xlarge` (16 / 32 / 251). A request gets the smallest that covers its CPU, memory and disk, so agent-env's default
  (1 vCPU, 8 GiB) runs on `default`. Which sizes an account can create depends on its plan.
- **Refused requests:** a request beyond `xlarge` is refused before anything is created, not shrunk.
- **Ignored requests:** `boot_mode` has no boat equivalent, so a `boot_mode` that is set logs a warning and has no
  effect.
- **Lifetime:** the sandbox's `timeout` is its boat auto-stop, and it is created with no snapshots, so boat stops it
  at that time, and its disk goes with it, even if a crashed run never tears it down.
- **Secrets:** every sandbox is created with none of the boat account's environment (`noEnv`): no secrets, logins
  or repositories of the account are in it.

## Networking

- **Ports:** each exposed port is hosted at a public HTTPS URL, `https://<sandbox>-<port>.on.boat.dev`, which fills
  `tunnel_urls`. It serves HTTP and WebSocket with no platform authentication.
- **Egress:** allow-all, or an allowlist of at most 100 domains, `*.` wildcards and public addresses or ranges, IPv4
  or IPv6. It is the sandbox's boat network policy, sent with the create, and the provider returns the sandbox only
  once its host enforces it. boat enforces it outside the VM, so one allowlist covers `dockerd` and every container.
  A domain entry allows TCP 443 and 80 to that name, and DNS answers only for allowed names; an address entry allows
  every protocol and port. An entry with a scheme, port or path, a private or reserved address, and more than 100
  entries are refused with `NetworkPolicyUnsupportedError` before anything is created, and a fallback chain skips to
  its next provider. A policy boat itself refuses, such as a wildcard on a public suffix like `*.com`, raises the
  same error, and so does a key without `network.write`; boat made nothing in either case.
- **Wildcards:** `*.example.com` covers `example.com` and every name under it, at any depth.
- **boat's own hosts:** `*.on.boat.dev` is added to every allowlist, with the other platforms' hosts, so a restricted
  agent can reach the environments it talks to. An allowlist of nothing therefore still reaches those hosts.
- **An unrestricted sandbox** sends no policy, so any key creates it. It then has the policy boat gives it by
  default: open, or the saved snapshot's. The handle's `network_policy` is always the one boat reports.
- **Image and object downloads:** with a store that signs URLs (S3, Cloud Storage), the sandbox fetches objects and
  image tarballs itself. Those whose host the allowlist doesn't cover, and everything in the local stores, go through
  a boat upload URL from this machine instead, which needs no egress. Image pulls and builds inside the sandbox still
  need their registries allowed.
- **Reconnect:** `get_sandbox` restores the ports and the applied policy.

## Attribution and cost

Every sandbox carries the label `agentenv.managed=true`, and agent-env's attribution, including
`[sandbox.attribution]` defaults, as `agentenv.attr.<key>` labels, up to boat's 20 labels. Its name is `ae-<random>`
followed by the attribution values. `GET /sandboxes?label=agentenv.attr.run_id=…` lists a run's sandboxes.

## Limits

boat refuses a create when a start limit of the plan is full (`429`), or when no machine is free (`503`), and says how
long to wait. The provider waits that long and tries again, up to 6 attempts, each refusal with a new idempotency key
and each lost answer with the same one, so a retry never makes a second sandbox. A wait longer than 2 minutes, such as
an hour's start limit, is raised at once instead of retried early, and so is a limit no wait clears.

## Cleanup

- A sandbox whose setup fails after it is created (ports, Docker readiness, policy) is deleted.
- If the caller is cancelled while the create is in flight, the provider deletes the sandbox that create makes once
  it answers.
- If a create fails after boat may have made the sandbox, the provider finds it by its `agentenv.create` label and
  deletes it.
- Whatever else happens, boat stops the sandbox at its `timeout`.
- `terminate` is idempotent: a sandbox that is already gone is not an error.

## Things to know

- **Commands run as `user`**, who has passwordless sudo and is in the `docker` group, so the `sudo` agent-env
  prefixes is kept. Each runs detached and is followed to its end, so it has no time limit.
- **Lost connections:** when a command's stream ends without an exit status, `exec` returns exit code -1.
  `exec_script` retries idempotent scripts on -1 only.
- **Images:** `create_vm(image=...)`, a disk image, is refused. Sandboxes boot boat's Ubuntu image, or the configured
  `snapshot`, and OCI images run under Docker inside them: a container-mode `deploy_sandbox` pulls and runs one.
- **Platform:** linux/amd64. GPUs are not supported.
- **The model key enters the sandbox:** an agent's `LITELLM_API_KEY` is passed in, as on other providers.

## Testing

`tst/integration/providers/sandbox_providers/boat_sandbox_smoke_test.py` runs against a real boat account when
`[sandbox.providers.boat.config]` resolves, for example with `make int-test-slow`. Otherwise it skips with
`agentenv-capability-missing: remote_sandbox`. Its allowlist test needs a key with `network.write`. The unit
tests are `tst/unit/providers/sandbox_providers/boat_sandbox_provider_test.py` and `boat_sandbox_test.py`, and run
offline against in-memory stand-ins for the SDK.
