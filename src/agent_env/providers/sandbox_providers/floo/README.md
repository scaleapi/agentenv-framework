# `floo` sandbox provider

Runs agent-env agent sandboxes on [Floo](https://getfloo.com) sandboxes: each
agent image boots in an isolated micro-VM, started by a configured command,
with a public HTTPS URL for its port.

This is a **container-mode** provider, like Modal's. A Floo sandbox runs no
image entrypoint by itself and offers no Docker daemon for agent-env to
drive, so it serves `agent_default` (agents), not env deploys that run
docker-compose inside the sandbox. Keep `default` on a VM provider or
`local` for environments.

## Set up

### 1. Install the extra

```bash
pip install 'agentenv-framework[floo]'      # or: uv add 'agentenv-framework[floo]'
```

### 2. Get a Floo API key

Create a key in the Floo dashboard. An org key acts in its org; a person's
key also needs `org_id` below. For local work, export it:

```bash
export FLOO_API_KEY=...
```

For a shared deployment, put it in your secret store instead and reference it
with `secret:floo_api_key`. Never put the key itself in `config.toml`. The
provider reads the key only from its config, never from the process
environment.

### 3. Configure

```toml
[sandbox]
agent_default = "floo"   # agents on Floo; environments stay on `default`

[sandbox.providers.floo.config]
api_key = "env:FLOO_API_KEY"
# org_id = "your-org-id"            # only for a person's key
command = ["python", "-m", "my_agent"]   # starts the image's server on its port
```

`command` is required: it is the argument list that starts the agent image's
server. One provider instance serves one command, so register a second
provider table under another name for a second agent shape.

## Configuration reference

All keys go under `[sandbox.providers.floo.config]`. Unknown keys are refused.

| Key            | Default                  | Meaning                                                                 |
| -------------- | ------------------------ | ----------------------------------------------------------------------- |
| `api_key`      | required                 | The Floo API key, as an `env:` or `secret:` reference.                  |
| `command`      | required                 | Argument list that starts the image's server.                           |
| `org_id`       | the key's org            | The org a person's key acts in.                                         |
| `app_name`     | `agent-env`              | The Floo app sandboxes are grouped under.                               |
| `api_url`      | `https://api.getfloo.com` | The Floo API endpoint.                                                 |
| `image_digest` | none                     | Pin every sandbox to this `sha256:` digest of the requested image.     |

## Resources and lifetime

- **Sizes:** Floo has three: 1 vCPU / 512 MiB / 4 GiB disk, 2 vCPU / 2 GiB /
  8 GiB, and 4 vCPU / 4 GiB / 16 GiB. A request gets the smallest size that
  covers its CPU, memory and disk; a request beyond the largest (agent-env's
  8 GiB memory default included) is refused before anything is created, so
  request a supported size explicitly.
- **Lifetime:** the sandbox's `timeout` is its hard maximum lifetime.
- **Images:** pulled by name from a public registry, or pinned by
  `image_digest`. Private-registry credentials, image builds and build
  contexts are not supported.
- **Platform:** linux/amd64. GPUs are not supported.

## Networking

- **Ports:** the exposed port gets a public HTTPS tunnel URL, which fills
  `tunnel_urls`. It reaches the port while the command runs.
- **Egress:** allow-all, or an allowlist of hostnames, `*.`
  wildcards and CIDRs, enforced outside the sandbox. A sandbox never reaches
  Floo's own network or another sandbox's.
- **Reconnect:** `get_sandbox` restores the exposed ports from the tunnels
  and the applied policy from the sandbox's tags (the SDK cannot read a
  sandbox's policy back, so the provider stores it there, beside the
  attribution tags).

## Things to know

- **File writes from a URL or the object store** stream through `base64 -d`
  over exec, as on Modal, so the image needs `sh` and `base64` for those;
  text writes use Floo's filesystem API.
- **No private network** between sandboxes, and `/dev/shm` cannot be sized.
- **Terminate is idempotent**, and a finished sandbox raises
  `SandboxNotFoundError` from `get_sandbox`.
- **Attribution** is carried as sandbox tags, and in the
  `Floo sandbox started` log line.

## Testing

`tst/integration/providers/sandbox_providers/floo_sandbox_smoke_test.py` runs
against a real Floo org when `[sandbox.providers.floo.config]` resolves, for
example with `make int-test-slow`. Otherwise it skips with
`agentenv-capability-missing: remote_sandbox`. The unit tests are
`tst/unit/providers/sandbox_providers/floo_sandbox_provider_test.py` and run
offline against an in-memory stand-in for the SDK.
