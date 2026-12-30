"""``docker`` as the integration tests run it: a build, pull, run or create, whose image comes from a registry, is run
again when the registry fails it the way registries now and then do, with a rate limit (429), a server error, a
timeout or a lookup or connection that failed. Anything else, a Dockerfile that doesn't build or a container that
doesn't start, fails the first time. A run or create is run again only when docker itself failed (exit 125), never for
what its container printed. Without this, a registry's bad minute on one shard turns main red."""

from __future__ import annotations

import logging
import re
import shlex
import subprocess
import time
from typing import Any

logger = logging.getLogger(__name__)

RETRY_PAUSES_S = (30, 60)
ERROR_CHARS = 2000
REGISTRY_COMMANDS = frozenset({"build", "pull", "run", "create"})
CONTAINER_COMMANDS = frozenset({"run", "create"})
DOCKER_FAILED = 125  # what docker run and create exit with when docker itself failed, as on a pull
TRANSIENT = re.compile(
    r"toomanyrequests|too many requests|too many failed login attempts"
    r"|\b50[0234] (?:internal server error|bad gateway|service unavailable|gateway time-?out)"
    r"|i/o timeout|tls handshake timeout|context deadline exceeded|client\.timeout exceeded|read timed out"
    r"|connection reset by peer|unexpected eof|no such host|temporary failure in name resolution"
    r"|server misbehaving|request canceled while waiting for connection", re.IGNORECASE)


def transient(output: str) -> bool:
    """Whether a failed docker command's output names a registry failure that running it again may get past."""
    return TRANSIENT.search(output) is not None


def docker_cli(*args: str, check: bool = False, text: bool = True, **kwargs: Any) -> subprocess.CompletedProcess:
    """``subprocess.run(["docker", *args], capture_output=True, ...)``, a registry command run again after each pause in
    ``RETRY_PAUSES_S`` while it fails transiently. With ``check``, a failure that outlasts them raises
    CalledProcessError, noting the end of docker's stderr, where docker says what failed."""
    command = ["docker", *args]
    pauses = RETRY_PAUSES_S if args and args[0] in REGISTRY_COMMANDS else ()
    for pause in (*pauses, None):
        result = subprocess.run(command, capture_output=True, text=text, **kwargs)
        output = result.stderr if text else (result.stderr or b"").decode(errors="replace")
        own = args[0] not in CONTAINER_COMMANDS or result.returncode == DOCKER_FAILED
        if result.returncode == 0 or pause is None or not own or not transient(output):
            break
        logger.warning("%s failed as a registry does now and then, so it runs again in %s s: %s",
                       shlex.join(command), pause, output.strip()[-ERROR_CHARS:])
        time.sleep(pause)
    if check and result.returncode != 0:
        error = subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
        error.add_note(f"docker's stderr: {output[-ERROR_CHARS:]}")
        raise error
    return result
