"""Where a gateway stack lives in its sandbox: the default single stack, or one slot of several sharing a VM.

Imports nothing from agent_env but ``constants``, so modules in the ``agent_env.env`` import chain can use it while
``agent_env.providers`` is still importing.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass

from agent_env.providers.env_providers.constants import GATEWAY_APP_DIR

SLOT_HOST_PORT_STRIDE = 1000
SLOT_IMAGE_REPOSITORY = "agentenv-slot-image"
#: Where a box keeps one directory per slot ever claimed (``claim_dir``).
CLAIMED_SLOTS_DIR = "/var/lib/agentenv-slots/claimed"
MAX_PORT = 65535
_STOP_WAIT_S = 10
_STOP_POLL_S = 0.2
_COMPOSE_PROJECT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_SHELL_SAFE_PATH = re.compile(r"/[A-Za-z0-9/_.-]*")
_DEFAULT_IMPLICIT_PROJECT = posixpath.basename(GATEWAY_APP_DIR)


def _check_shell_safe_path(field: str, path: str) -> None:
    """Paths are interpolated unquoted into shell scripts, so only absolute paths of a plain charset pass."""
    if not _SHELL_SAFE_PATH.fullmatch(path) or ".." in path.split("/"):
        raise ValueError(f"{field} {path!r} must be absolute, use only letters, digits, '/', '_', '.' or '-', and have no '..'")


@dataclass(frozen=True)
class StackLayout:
    """Where one gateway stack lives in its sandbox: its compose dir and project, its block of host ports and its scratch files.

    The default is the one stack a sandbox has always held. A slot is one of several stacks sharing a VM, so each gets its
    own dir, compose project, host ports and scratch names; container ports and service names are the same in every stack.
    """

    app_dir: str = GATEWAY_APP_DIR
    compose_project: str | None = None
    host_port_offset: int = 0
    scratch_prefix: str = "/tmp/"

    def __post_init__(self) -> None:
        _check_shell_safe_path("app dir", self.app_dir)
        _check_shell_safe_path("scratch prefix", self.scratch_prefix)
        if self.compose_project is not None:
            if not _COMPOSE_PROJECT_NAME.fullmatch(self.compose_project):
                raise ValueError(
                    f"compose project {self.compose_project!r} must be lowercase letters, digits, '-' or '_', starting with a letter or digit"
                )
            if self.compose_project == _DEFAULT_IMPLICIT_PROJECT:
                raise ValueError(
                    f"compose project {self.compose_project!r} is the default stack's implicit project (the basename of {GATEWAY_APP_DIR})"
                )
        if self.host_port_offset < 0 or self.host_port_offset % SLOT_HOST_PORT_STRIDE:
            raise ValueError(f"host port offset {self.host_port_offset} must be a non-negative multiple of {SLOT_HOST_PORT_STRIDE}")
        if self.compose_project is None and (
            self.app_dir != GATEWAY_APP_DIR or self.host_port_offset or self.scratch_prefix != "/tmp/"
        ):
            raise ValueError("a layout that differs from the default stack's must name its compose project")

    @property
    def is_slot(self) -> bool:
        """A slot names its compose project; only the default stack leaves it to compose."""
        return self.compose_project is not None

    @property
    def slot_index(self) -> int | None:
        """The index ``for_slot`` made this layout for; None for the default stack, or a slot layout built by hand."""
        index = (self.compose_project or "")[1:]
        if not (self.is_slot and self.compose_project.startswith("s") and index.isascii() and index.isdigit()):
            return None
        return int(index) if self == StackLayout.for_slot(int(index)) else None

    @classmethod
    def for_slot(cls, index: int) -> StackLayout:
        """Slot ``index`` of a shared VM: compose project ``s{index}`` names its dir and scratch files, its host ports are the index's block.

        The project is the hub's slot index, so the two cannot disagree. It is unique only within one docker daemon, which
        each Modal VM has to itself, so slots are for VMs, not local sandboxes sharing the host's daemon. Block 0 is the
        default stack's: a VM holds the default stack or slots, never both, but a slot starting one stride up keeps a
        mix-up from publishing on the default stack's ports. The gateway
        (18765) publishes on ``18765 + (index + 1) * 1000``, so 45 is the highest usable index; ``host_port`` raises past it.
        """
        if index < 0:
            raise ValueError(f"slot index must be >= 0, got {index}")
        project = f"s{index}"
        return cls(
            app_dir=f"{GATEWAY_APP_DIR}/{project}",
            compose_project=project,
            host_port_offset=(index + 1) * SLOT_HOST_PORT_STRIDE,
            scratch_prefix=f"/tmp/{project}-",
        )

    @property
    def slot_image_prefix(self) -> str:
        """What every image tag this slot's loads give begins with, so its teardown finds them and no other slot's."""
        if not self.is_slot:
            raise ValueError("only a slot's images are tagged for it")
        return f"{SLOT_IMAGE_REPOSITORY}/{self.compose_project}-"

    @property
    def claim_dir(self) -> str:
        """Where the box keeps this slot's claim: ``owner``, the one booking that may ever deploy into it, and ``lease``,
        there from a deploy's claim until the slot's teardown has removed everything else (``claim_slot``)."""
        if not self.is_slot:
            raise ValueError("only a slot is claimed; the default stack has its VM to itself")
        return f"{CLAIMED_SLOTS_DIR}/{self.compose_project}"

    @property
    def compose_file(self) -> str:
        return f"{self.app_dir}/docker-compose.yml"

    @property
    def init_schemas_file(self) -> str:
        return f"{self.app_dir}/init-schemas.sql"

    @property
    def artifact_staging_dir(self) -> str:
        return f"{self.app_dir}/_artifact_staging"

    @property
    def compose_argv(self) -> tuple[str, ...]:
        """``docker compose`` bound to this stack's file and, for a slot, its project."""
        project = ("-p", self.compose_project) if self.is_slot else ()
        return ("docker", "compose", "-f", self.compose_file, *project)

    @property
    def compose_command(self) -> str:
        return " ".join(self.compose_argv)

    @property
    def compose_command_from_app_dir(self) -> str:
        """``docker compose`` for a script that has changed into ``app_dir``, where compose finds this stack's file."""
        project = f" -p {self.compose_project}" if self.is_slot else ""
        return f"docker compose{project}"

    def to_record(self) -> dict | None:
        """What a deploy record keeps of this layout, so a reload finds the same stack; None for the default stack."""
        if not self.is_slot:
            return None
        return {"app_dir": self.app_dir, "compose_project": self.compose_project,
                "host_port_offset": self.host_port_offset, "scratch_prefix": self.scratch_prefix}

    @classmethod
    def from_record(cls, data: object) -> StackLayout:
        """The layout a deploy record kept; the default stack for a record that kept none. Raises for one that isn't a
        valid slot layout, so a damaged record never sends a slot's commands to the default stack."""
        if data is None:
            return DEFAULT_STACK_LAYOUT
        fields = ("app_dir", "compose_project", "host_port_offset", "scratch_prefix")
        if not isinstance(data, dict) or set(data) != set(fields):
            raise ValueError(f"a recorded stack layout must have exactly the fields {fields}, got {data!r}")
        if not isinstance(data["host_port_offset"], int) or isinstance(data["host_port_offset"], bool):
            raise ValueError(f"a recorded stack layout's host_port_offset must be an int, got {data['host_port_offset']!r}")
        layout = cls(**data)
        if not layout.is_slot:
            raise ValueError(f"a recorded stack layout must be a slot's, got {data!r}")
        return layout

    @property
    def teardown_script(self) -> str:
        """``teardown_script_of`` with no claim to check: it tears the slot down whoever holds it now."""
        return self.teardown_script_of(None)

    def teardown_script_of(self, claim: str | None) -> str:
        """A root shell script that removes this slot's stack and nothing else on the VM: every container, volume and
        network its compose project labels, then the image tags its loads gave (``slot_image_prefix``), then its dir and
        scratch files, and last its claim's lease, so its owner may claim it again. An image another slot also loaded
        keeps that slot's tag. Idempotent, and it needs no compose file, so it also clears a slot whose deploy failed
        before writing one; a network or tag another teardown of the slot removed meanwhile counts as removed. Raises
        for the default stack, which has the VM to itself and goes with it, and for any layout not made by ``for_slot``:
        a hand-built project such as ``s1-x`` would have its files caught by ``s1``'s glob.

        With ``claim``, it first marks ``claim`` revoked (``revoked_path``), so a claim of it still on its way to the box,
        such as one whose caller was cancelled, is refused when it arrives rather than granted after this teardown.
        Then it tears down only that deploy's stack: it takes the lease for the teardown when none is held,
        so no deploy claims the slot partway through, and when another claim holds the lease it leaves the slot as it
        is and succeeds, as that claim was only granted once ``claim``'s stack was gone.

        Every teardown, with or without ``claim``, holds the slot's teardown lock (``claim_lock``) from its start until
        it exits, as ``claim_slot`` does around a claim. So it runs wholly before or wholly after any claim: a claim
        granted while it waits keeps its lease, and a repeated teardown (a retry while the first still runs) waits for
        the first to finish rather than ending a stack claimed after it.

        Before it lists anything it kills every process working in ``app_dir``, such as a ``compose up`` of this slot
        whose caller was cancelled while the command ran on, and waits up to ``_STOP_WAIT_S`` for them to end, so no
        container is created after the list. A ``compose up`` that reaches the box later can't start, as ``app_dir``
        is gone by then."""
        if not self.is_slot:
            raise ValueError("only a slot's stack is torn down on its own; the default stack ends with its VM")
        if self.slot_index is None:
            raise ValueError(f"only a layout made by StackLayout.for_slot is torn down, so its dir and scratch glob "
                             f"can't reach another stack's files; got {self}")
        label = shlex.quote(f"label=com.docker.compose.project={self.compose_project}")
        lease = shlex.quote(f"{self.claim_dir}/lease")
        if claim is not None:
            check_claim(claim)
        locked = [f"mkdir -p {shlex.quote(self.claim_dir)}/revoked", f"exec 9>{shlex.quote(self.claim_lock)}", "flock 9"]
        held = locked if claim is None else [
            *locked,
            f": > {shlex.quote(self.revoked_path(claim))}",
            f"if mkdir {lease} 2>/dev/null; then printf %s {shlex.quote(claim)} > {lease}/claim",
            f'elif [ "$(cat {lease}/claim 2>/dev/null)" != {shlex.quote(claim)} ]; then '
            f'echo "another deploy holds slot {self.compose_project}, so it is left as it is"; exit 0',
            "fi",
        ]
        return "\n".join([
            "set -eu",
            *held,
            "cd /",
            *self._stop_script(),
            f"containers=$(docker ps -aq --filter {label})",
            '[ -z "$containers" ] || docker rm -f -v $containers >/dev/null',
            f"volumes=$(docker volume ls -q --filter {label})",
            '[ -z "$volumes" ] || docker volume rm -f $volumes >/dev/null',
            f"networks=$(docker network ls -q --filter {label})",
            'for network in $networks; do',
            '  if ! docker network rm "$network" >/dev/null && docker network inspect "$network" >/dev/null 2>&1; then exit 1; fi',
            'done',
            f"tags=$(docker images --format '{{{{.Repository}}}}:{{{{.Tag}}}}' "
            f"--filter {shlex.quote(f'reference={self.slot_image_prefix}*')})",
            'for tag in $tags; do',
            '  if ! docker rmi "$tag" >/dev/null && docker image inspect "$tag" >/dev/null 2>&1; then exit 1; fi',
            'done',
            f"rm -rf {shlex.quote(self.app_dir)} {shlex.quote(self.scratch_prefix)}*",
            f"rm -rf {lease}",
        ])

    def _stop_script(self) -> list[str]:
        """Shell lines that kill every process, other than the script's own shell, whose working dir is ``app_dir``
        or below it, then wait for them to end. A process that ended has no working dir to read."""
        app_dir = shlex.quote(self.app_dir)
        polls = int(_STOP_WAIT_S / _STOP_POLL_S)
        return [
            'working() { for proc in /proc/[0-9]*; do',
            '  [ "${proc#/proc/}" != "$$" ] || continue',
            '  cwd=$(readlink "$proc/cwd" 2>/dev/null) || continue',
            f'  case "$cwd" in {app_dir} | {app_dir}/*) printf "%s " "${{proc#/proc/}}";; esac',
            'done; }',
            'pids=$(working)',
            'if [ -n "$pids" ]; then',
            '  kill -9 $pids 2>/dev/null || true',
            f'  for _ in $(seq {polls}); do [ -n "$(working)" ] || break; sleep {_STOP_POLL_S}; done',
            '  if [ -n "$(working)" ]; then echo "processes in the slot dir did not end: $(working)"; exit 1; fi',
            'fi',
        ]

    @property
    def claim_lock(self) -> str:
        """The file a slot's claims and claim-scoped teardowns lock, one at a time."""
        return f"{self.claim_dir}/teardown.lock"

    def revoked_path(self, claim: str) -> str:
        """The marker a teardown under ``claim`` leaves, after which ``claim`` is never granted."""
        check_claim(claim)
        return f"{self.claim_dir}/revoked/{claim}"

    def scratch_path(self, name: str) -> str:
        return f"{self.scratch_prefix}{name}"

    def host_port(self, port: int) -> int:
        """The host port this stack publishes ``port`` on; raises if the shift leaves the port range."""
        shifted = port + self.host_port_offset
        if shifted > MAX_PORT:
            raise ValueError(f"port {port} shifted by {self.host_port_offset} is past {MAX_PORT}")
        return shifted


DEFAULT_STACK_LAYOUT = StackLayout()
_CLAIM = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_claim(claim: object) -> None:
    """Raise unless ``claim`` is a claim id a slot's files can be named by: 1 to 64 letters, digits, '_' or '-'."""
    if not isinstance(claim, str) or not _CLAIM.fullmatch(claim):
        raise ValueError(f"a slot's claim must be 1 to 64 letters, digits, '_' or '-', got {claim!r}")
