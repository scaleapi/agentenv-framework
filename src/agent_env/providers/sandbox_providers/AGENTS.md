# AGENTS.md: writing a sandbox provider

How to add a compute backend that agent-env runs its envs, agents and verifiers on. The repository-wide rules are in
the root `AGENTS.md`.

A sandbox provider hands agent-env a machine; agent-env then loads Docker images, starts containers, copies files in
and runs verifiers over that machine's shell. A provider is two classes:

- a `SandboxProvider` (`sandbox_provider.py`) that creates sandboxes and reconnects to them by id;
- a `Sandbox`, almost always a `VmSandbox` (`sandbox.py`), the handle to one machine: `exec`, `terminate`,
  `tunnel_urls`.

Read `boxd/` (the smallest complete VM provider) and `e2b/` before writing anything. `tensorlake/`, `vercel/` and `tenki/`
are further VM backends; `modal_sandbox.py` is a container backend; `local_docker/` runs on this machine's Docker, with the relay a container closed off from every network is reached through.

## Workflow

1. Ask which platform it is for. Pick a registry name: lowercase letters, digits and underscores (`acme_cloud`). It is the
   entry-point name, the `[sandbox.providers.<name>]` table and `Sandbox.type`.
2. Decide whether it ships in its own package or in this repository (below). For this repository, open an issue first, as
   `CONTRIBUTING.md` says.
3. Implement a VM backend with the platform's Python SDK.
4. Write unit tests with the SDK injected and no network.
5. The user puts credentials in the environment or the secrets file. Never ask for one in the conversation and never
   print one.
6. Run `agent-env plugin check` (out of tree), then `agent-env run hello --sandbox <name>`. If either fails and you
   cannot fix it, stop and show the output.
7. Report each item of the checklist as passed or failed, with command output.

## Pick a shape

| Shape | The platform gives you | You implement | You inherit |
|---|---|---|---|
| VM backend (recommended) | a Linux machine you can `exec` into, with Docker | `create_vm`, `create_sandbox` (a wrapper over `create_vm`), `get_sandbox`, a `VmSandbox` | `create_container` (create a VM, log in, pull, run), image loading and building, file staging |
| Container backend | an image booted directly, with a port exposed | `create_sandbox`, `get_sandbox`, a `Sandbox` with `exec` and the `write_file_*` methods | nothing |

Nothing on `SandboxProvider` is abstract, but registration still refuses a class that overrides neither `create_sandbox`
(container) nor `create_vm` (vm) with `must implement create_sandbox or create_vm`, through an entry point and through
config alike; a provider missing `get_sandbox` registers and fails on its first reconnect. `SUPPORTED_SANDBOX_MODES` is
derived from which of the two you override. A container backend cannot run envs that deploy onto a VM or
`deploy_sandbox` steps with `sandbox_mode: vm`.

A VM backend must override `create_sandbox` too, though registration does not ask for it: an agent's sandbox is made by
`create_sandbox`, whose base raises `NotImplementedError`, so a provider with only `create_vm` fails the first time an agent
is deployed on it. Most VM providers here do the same: `create_sandbox` ignores `image_name` and `env`, calls `create_vm`
with `exposed_ports=[port]` and returns the VM, and the deploy then loads and starts the image on it. See
`boxd/provider.py`. The rest of this file assumes a VM backend.

## Provider contract

| Method | Required | Called by |
|---|---|---|
| `create_vm(*, image, boot_mode, cpu, memory, disk_size_gb, timeout, exposed_ports, setup_for_gateway, attribution, network_policy, env) -> VmSandbox` | VM backend | env deploys, `deploy_sandbox` in VM mode, `create_container`, and your `create_sandbox`; with a computer's disk form as `image` (an image holding `/disk/disk.img`) and its `env`, a computer env's deploy and gate 3, on a provider whose `disk_image_platforms()` names the disk's platform: boot the disk, `env` in its NoCloud seed (`computers/disk/linux/launcher/` boots one under QEMU), reached on `exposed_ports`, with no exec channel into it |
| `create_sandbox(*, image_name, port, env, cpu, memory, disk_size_gb, timeout, attribution, network_policy) -> Sandbox` | yes (a VM backend wraps `create_vm`) | an agent's sandbox (`provider.create_sandbox`); `create_container` of a container-only backend |
| `get_sandbox(sandbox_id) -> Sandbox` | yes | every step after the one that created the sandbox, and teardown |
| `terminate_sandbox(sandbox_id)` | no | teardown. The default calls `get_sandbox` then `terminate()`, and treats `SandboxNotFoundError` as done; override when you can terminate without a live handle |
| `create_shared_box(box_id, size, *, timeout, exposed_ports, setup_for_gateway, attribution, network_policy) -> VmSandbox` | no | the caller that books slots (see Slots of a shared box): a VM for `size.slots` tasks' slots. The default raises `NotImplementedError`; `modal_vm` asks Modal for `size`'s requests with its limits as the most it may grow to, and tags the VM with `SHARED_BOX_TAG` at create, refuses to end it from its handle's `terminate()` or `terminate_sandbox`, raising `SharedBoxTerminateRefused`, and ends it only through `terminate_shared_box(sandbox_id, box_id)`. Its VM runs `_SHARED_BOX_IMAGE`, every container under gVisor in a user namespace, and set up for a gateway it gets the firewall in `shared_box_walls.py` that walls its slots apart, caps each slot's cgroup (`slot_limits_script`), then `verify_walls` runs the probes in `shared_box_selftest.py`: once every one passes and its two probe slots are torn down, it tags the box with `WALLS_TAG` at the current `WALLS_VERSION`, the only writer of that tag; a box whose caps or probe fail is ended through `terminate_shared_box` and the error says why |
| `get_shared_box(sandbox_id, box_id) -> VmSandbox` | no | a slot deploy and `release_slot`: reattach to shared box `box_id`. The default raises `NotImplementedError`; `modal_vm` raises `SharedBoxMismatch` for a sandbox tagged as another box or none, and its handle's `walls_verified` is true only when the box carries `WALLS_TAG` |
| `create_container(...)` | inherited | containers that run an env or agent image. Override only when the platform boots images natively. Its `shm_mb` is the MiB the container's `/dev/shm` holds (`--shm-size` on the default VM path), passed only where `SHARED_MEMORY` is on |
| `reset_container(sandbox, *, image_name, port, env, shm_mb)` | inherited | a computer env's reset, which replaces the container `create_container` ran with a fresh one on the same sandbox and port, its `/dev/shm` as before. The default works on a VM backend; one whose sandbox is the container itself raises `NotImplementedError` |
| `native_platforms()` | no | a computer env's deploy and gate 3, which boot a build only on a provider that runs its arch without emulation. The default is `linux/amd64`; local Docker returns this machine's |
| `disk_image_platforms()` | no | the same for a computer's disk form: the platforms whose disks `create_vm` boots without emulation. The default is none; local Docker returns this machine's where it can pass `/dev/kvm` to a container, and `modal_vm` `linux/amd64` and `windows/amd64`, booting the launcher as its sandbox's image under nested virtualization, a Windows disk's base carried beside it |
| `vm_bundle_platforms()` | no | the same for a computer's vm_bundle form, a whole saved VM (`format = "lume"`): the platforms, as `<os>/<arch>`, whose VM bundles `create_vm` boots. The default is none; `lume` returns `macos/arm64` on an Apple Silicon Mac. A provider that names one implements the VM-bundle methods below too |
| `reset_vm(sandbox, *, image, env)` | no | a computer env's reset of a disk `create_vm` booted: boot it afresh on the same sandbox and ports. The default raises `NotImplementedError`; local Docker and `modal_vm` run the launcher's `launch reset` in the sandbox hosting it, with `env` on its stdin |
| `has_vm_bundle(image)`, `delete_vm_bundle(image)`, `open_builder(image, name, build)`, `keep_builder(builder)`, `ssh_password` | when `vm_bundle_platforms()` names a platform | a macOS computer's compose, and a deploy on a Mac that doesn't hold the env's VM bundle: `open_builder` boots a clone of the base `image`, named `name`, with the folder `build` (named `agentenv-build`) shared read-write, and its sandbox's `exec_with_output` runs over ssh as the session user, whose sudo reads `ssh_password` from that folder; `keep_builder` shuts it down from inside and keeps it, returning `local:<name>`; `has_vm_bundle` says whether this machine holds a `local:` VM bundle, and `delete_vm_bundle` deletes one, as a compose does one that failed its probe. Here `create_vm` boots `image`, `local:<name>` or a registry reference pinned by digest, with `env` as the protocol's seed in a folder the VM shares, and `reset_vm` clones it afresh. See `lume/provider.py` |
| `prepare_image(image, *, attribution)` | no | before a sandbox is asked for an image, outside any creation deadline; build a context-only image here, and pull one with an `image_digest` by it, building it from its context when it can't be pulled |
| `from_config(**config)` | no | receives `[sandbox.providers.<name>.config]` with `secret:` references resolved. Override to fail early with a `ConfigError` that names the missing key (`boxd` also rejects unknown keys) |
| `close()` | no | release SDK clients |

- Units: `cpu` in cores, `memory` in MiB, `disk_size_gb` in GB, `timeout` is the sandbox lifetime in seconds.
- `attribution` is an open `dict[str, str]` of cost-attribution tags. Pass it through `apply_default_attribution` and carry
  every key onto the sandbox as tags or metadata.
- A parameter the platform cannot honour is logged as ignored, never approximated. A request it cannot satisfy (an image it
  cannot boot, a size above its largest) raises `ValueError`; do not boot something else.
- A URL handed to `write_file_from_url`, or inside a script handed to `exec_script`, may be signed. Do not log it or the
  script on a logger of your own, and do not put either in an exception: `load_artifact` redacts URL queries only on
  the `httpx` logger and the local Docker provider's, and only for logging done in the task that awaits the call.
- A container backend, whose sandboxes have no Docker host agent-env can exec on, sets `booted_image` on the sandbox
  its `create_sandbox` or `create_container` returns: the image it booted, as `RanImage(reference, digest, source)`
  (`sandbox.py`), its source the backend's own `type` when the digest is an id of its own, as Modal's built image's is,
  so a run records the digest that ran (`images.py`). It's set at creation
  only: `get_sandbox` doesn't restore it, so nothing reads it off a reattached sandbox. Without it, a run records the
  reference the deploy asked for, whose digest is known only when it's pinned. A VM backend needs nothing: the run
  reads the image a container runs from the VM's Docker daemon.
- `get_sandbox` may run in another process, on a provider built fresh from config. Whatever the handle needs that the
  platform cannot report back (exposed ports, applied network policy) must be stored with the sandbox at creation, in
  platform metadata or tags, and read back there. `e2b` keeps its exposed ports in sandbox metadata for this reason.
- A sandbox that is gone raises `SandboxNotFoundError` from `get_sandbox`.

### Slots of a shared box

A shared box holds `SharedBoxSize.slots` runs' stacks (`slot_limits.py`). Each slot's containers run in the cgroup
`slot_cgroup(index)`, capped at `SlotLimits(memory_mb, cpus, pids)`, with no swap; the box's memory limit is every slot's
memory plus `host_reserve_mb`, so the slots can't overcommit it, and its CPU limit is every slot's CPUs.

- Deploy: `MultiEnv.deploy(..., slot=SharedBoxSlot(sandbox_type, sandbox_id, box_id, index, owner))`, or
  `EnvironmentGatewayProvider.deploy(..., slot=...)`. The box is reattached with `get_shared_box` on the slot's own
  backend, and the stack gets `StackLayout.for_slot(index)`. It's refused with `ValueError` unless the box's handle has
  `walls_verified` (read from the box, never passed in). Before any image loads it's refused, the slot left as it is,
  when the slot's cgroup is missing or uncapped (`RuntimeError`), when the env's `cpu` or `memory_mb` is above the
  slot's caps (`ValueError`), and by `claim_slot` (`RuntimeError`) when anything still carries the slot's compose
  project, when another owner claimed the index first, or when another deploy holds its lease. The first claim gives
  the index to its owner for the box's life (`<claim_dir>/owner`); the owner may deploy into it again, as a retry
  rebuilding its stack does, once the slot's teardown has removed the previous stack and with it the lease
  (`<claim_dir>/lease`). Once up, the deploy fails and
  tears the slot down unless every container runs in the slot's cgroup (`check_slot_placement`) and the door answers
  401 without the token. A `SharedBoxSlot` whose index has no walls raises `ValueError`. Another env provider refuses
  `slot`.
- Release: the env's `close()`, a run's teardown (its env record keeps the layout) and `release_slot(slot)` all run
  `tear_down_slot`: it removes the slot's containers, volumes, networks, image tags (`agentenv-slot-image/s<index>-*`),
  files and lease, and leaves the box and every other slot running. It's idempotent and raises if anything is left. A
  slot deploy that fails tears its slot down too. `release_slot` and a run's teardown reattach the box with
  `get_shared_box` (the env record keeps its box and claim as `slot_claim`): a box that is gone or has exited took the
  slot with it, and a sandbox that is another box raises. A run's teardown records a released slot as
  `<sandbox_id>#s<index>#<claim>`, so each deploy into a slot is released on its own.
- On a shared box, `load_docker_images`, `pull_images` and `build_images` raise: a slot's images go on the box only
  through `load_slot_images`, under tags of its own. A slot snapshot, which builds an image on the box, raises
  `NotImplementedError`.

### Declarations

Class variables the rest of agent-env reads instead of asking which provider it has. A provider that declares nothing has its
sandboxes off this machine, runs containers' images by name, has no private network, and isn't trusted to carry WebSockets.

| Variable | Set it when |
|---|---|
| `ON_THIS_MACHINE`, `REACHES_HOST_AT` | the sandboxes run on this machine (local Docker, a local VM) |
| `CONTAINER_ACCEPTS` | `create_container` runs images other than by name: `Accepts.LOADABLE` (tar.gz, registry name or build context), `Accepts.NAME_OR_CONTEXT` |
| `SANDBOX_ACCEPTS` | an agent's sandbox runs different images than the default (a provider that implements `create_vm` defaults to `LOADABLE`) |
| `PRIVATE_NETWORK` | `create_container(private_network=True)` puts containers on a network they share |
| `WEBSOCKETS` | its sandboxes' exposed ports carry WebSockets both ways, as `tst/integration/providers/sandbox_providers/websockets_live_test.py` or its tunnel's documentation show; a computer with a website browser among its apps, whose CDP address agents reach by WebSocket, refuses a provider without it at preflight, and a chain skips it at deploy |
| `SHARED_MEMORY` | the container `create_container` or `reset_container` runs has the `/dev/shm` their `shm_mb` asks for, or more: sized to it, or larger by default, as Modal's host-sized tmpfs is. A deploy passes `shm_mb` to no other provider and logs that the container keeps its default. Derived when undeclared: on for the default VM path, off for a container-only backend and for a class that overrides either method |

## Sandbox handle contract

| Member | Contract |
|---|---|
| `type` | must equal the registry name. agent-env terminates a sandbox whose type differs and raises `SandboxProviderTypeError` |
| `sandbox_id` | the platform's id; `get_sandbox` must accept it |
| `mode` | `"vm"` for a VM sandbox |
| `tunnel_urls` | `{port: url}` for every exposed port, filled in by the time `create_*` returns. Each URL must be reachable from wherever agent-env and the agent run; `https://` for a remote backend |
| `vnc_url` | `None` unless the platform serves one |
| `network_policy` | the policy actually applied, or `None` when you cannot tell |
| `platform` | the image platform it runs; `linux/amd64` by default, set another when the provider creates it |
| `exec(*argv)` | returns an object with async `stdout.read()` and `stderr.read()` (bytes) and async `wait()` (exit code). If the platform takes one command string, build it with `shlex.join(argv)` |
| `terminate()` | abstract; idempotent: terminating a sandbox that is already gone is not an error |
| `exit_status()`, `output_tail(lines)` | optional: the exit status of the process `create_container` or a disk's `create_vm` made the sandbox run, once it has exited, else `None`; and the last `lines` lines it wrote, a disk's console among them. A computer's boot stops waiting within seconds of that process exiting and puts its last lines in its error. The defaults, `None` and `[]`, leave a boot waiting out its readiness timeout. Local Docker reads its container's; `modal` and `modal_vm` their sandbox's process, its output only once it has exited; `coreweave` its container's, its output only while the sandbox runs |

Everything else is built on `exec`. `exec_script` runs `sudo bash -c <script>`, so the exec user needs passwordless sudo.
When the transport drops without an exit status, return exit code `-1`: callers retry idempotent commands on `-1` and on
nothing else.

## The machine

A VM sandbox must provide:

- a Docker daemon and the Docker Compose v2 plugin (`docker compose version` succeeds): the gateway starts every service of
  an env with `docker compose up`;
- `bash`, `curl`, `base64`, `tail`, `head` and passwordless sudo;
- outbound HTTPS to the configured object store, whose signed URLs deliver image tarballs and files (a store that cannot
  sign sends bytes over `exec`, which works but is slower);
- outbound access to the configured image registry, which `load_docker_images` and `create_container` pull from;
- inbound reachability of each exposed port through `tunnel_urls`.

`VmSandbox.wait_for_vm` polls until `exec` works and `/var/lib/docker` exists. `VmSandbox.setup_vm_for_gateway` calls it,
then opens each exposed port with `iptables`. Override both when the platform differs, as `e2b` does: it starts `dockerd`,
checks `docker compose version` up front so a bad base image fails at create time, and skips the firewall step.

## Lifecycle

1. A step calls `create_vm(exposed_ports=[...], timeout=..., attribution=...)`.
2. With `setup_for_gateway=True` (the default), `create_vm` calls `setup_vm_for_gateway` before it returns. If setup fails,
   terminate the sandbox, then re-raise.
3. agent-env gets the env's images onto the VM with `load_docker_images` (a tar.gz is loaded, a registry image pulled, a
   build context built), writes `docker-compose.yml` over `exec` and runs `docker compose up -d`.
4. `tunnel_urls[port]` goes to the agent.
5. Later steps, possibly in other processes, call `get_sandbox(sandbox_id)`.
6. Teardown calls `terminate_sandbox(sandbox_id)`.

## Network policy and reachability

| Hook | Default | Set it when |
|---|---|---|
| `supports_network_policy(policy)` | unrestricted egress only | the platform can enforce an outbound allowlist; apply it at create time and set `sandbox.network_policy` |
| `EGRESS_HOSTS` | none | tunnel URLs live on a domain (`*.acme.app`) that allowlisted workloads must still reach |
| `URL_REWRITES` | none | the platform issues internal URLs that callers outside it must reach by another host |
| `CONTAINER_ENV`, `REQUEST_HEADERS` | none | URLs need a credential: name it in `CONTAINER_ENV` (an `env:` or `secret:` reference) and attach it per host in `REQUEST_HEADERS` |
| `shares_network_with(sandbox_type)` | same provider only | sandboxes on another provider can reach yours directly |

When asked for a policy it cannot enforce, a provider refuses rather than creating an unrestricted sandbox: call
`refuse_unenforceable_policy(self, network_policy)` at the top of `create_vm`, and of `create_sandbox` when it does not delegate to `create_vm`. A fallback chain skips a provider whose
`supports_network_policy` says no.

## Register and configure

Out of tree, ship the provider in its own distribution; no fork is needed.

```toml
[project]
dependencies = ["agentenv-framework>=<oldest release you test against>"]

[project.entry-points."agent_env.sandbox_providers"]
acme = "agentenv_acme.provider:AcmeSandboxProvider"
```

```toml
# .agentenv/config.toml
[sandbox]
default = "acme"              # or "acme,local" for a fallback chain
agent_default = "acme"

[sandbox.providers.acme.config]
api_key = "secret:acme_api_key"
region = "us-east-1"
```

- Every key in the config table goes to `from_config` as a keyword argument.
- `secret:NAME` is resolved by the configured secret store; the default reads the environment variable `NAME`, or the same
  key in its secrets file. Credentials reach the provider only this way; it never reads `os.environ`.
- The entry-point name, the config table name and `Sandbox.type` are one string.
- `agent-env plugin list` and `agent-env plugin check` show whether the provider loaded and why not.
- While developing, skip packaging with `impl = "agentenv_acme.provider:AcmeSandboxProvider"` in
  `[sandbox.providers.acme]`.

In this repository, a built-in also needs: its package under `providers/sandbox_providers/<name>/` (`provider.py`,
`sandbox.py`); an entry in `_BUILTIN_SANDBOX_PROVIDERS` (`sandbox_provider.py`); an optional-dependency extra in
`pyproject.toml` for the SDK, added to the `dev` extra so CI exercises it, with the SDK imported only where it is used; and
a line for it in the root `AGENTS.md` provider lists. `network_policy_stamping_test.py` fails until you add a factory for
the new one to its `FACTORIES`; also add a row to the table in `provider_capabilities_test.py`, which nothing forces. Say in
the PR what the website docs should cover.

## Tests

1. Unit tests, SDK injected, no network, in `tst/unit/providers/sandbox_providers/`. `E2BSandboxProvider` takes its SDK
   class as a constructor argument, and `boxd_fakes.py` and `tenki_fakes.py` show fake SDKs. Cover `create_vm`, `get_sandbox`
   from a fresh provider, idempotent `terminate` and the network-policy paths.
2. The smallest live check: `agent-env run hello --sandbox <name>`.
3. A live smoke test in `tst/integration/providers/sandbox_providers/`, modelled on `boxd_sandbox_smoke_test.py`: create a
   VM, run a container on an exposed port and reach it through `tunnel_urls`, reconnect with `get_sandbox` from a fresh
   provider and check ports and policy survive, then terminate twice. In this repository, add `<name>` to `remote_sandbox_is_available`
   in `tst/util/capabilities.py` first (it raises `ValueError` for an unknown name, which stops collection), then gate the
   test with `skip_without_remote_sandbox("<name>")` so it declares its skip instead of failing.
4. An env deploy, last: it exercises the gateway, image loading and `docker compose`, so it needs a gateway image and a
   registry your sandboxes can pull from.

## Checklist

- [ ] `create_vm`, `create_sandbox` (wrapping `create_vm`) and `get_sandbox` are implemented and `Sandbox.type` equals the registry name.
- [ ] A sandbox that fails setup is terminated before the error is re-raised.
- [ ] `get_sandbox` on a freshly built provider restores exposed ports and applied network policy.
- [ ] `terminate` is idempotent and a gone sandbox raises `SandboxNotFoundError` from `get_sandbox`.
- [ ] `docker compose version` succeeds on the base image and a container on an exposed port is reachable through
      `tunnel_urls`.
- [ ] Ignored parameters are logged, unsatisfiable requests rejected, unenforceable policies refused.
- [ ] Credentials reach the provider only through `from_config`.
- [ ] `agent-env plugin check` passes and `agent-env run hello --sandbox <name>` succeeds.
