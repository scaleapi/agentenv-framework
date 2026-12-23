"""Each function outside the sandbox providers that starts a container notes the image it runs for the run that deploys
it (``images.note_image``, ``note_compose_images`` or ``deployed.ran_image``), so a run's records list it; one that
starts containers no run deploys, or a helper whose callers note what it starts, says why here. A deploy path that
forgets is otherwise silent: a sandbox with nothing noted reads as one a resume carried over. A helper's name is among
``STARTS``, so each of its callers is held to the same rule."""

import ast
import io
import pathlib
import re
import tokenize
from typing import Iterator

import pytest

SRC = pathlib.Path(__file__).resolve().parents[4] / "src" / "agent_env"
PROVIDERS = "providers/sandbox_providers/"
STARTS = re.compile(r'\bcreate_container\(|\bcreate_sandbox\(|\breset_container\(|\bdocker (?:run|create)\b|\brun -d\b'
                    r'|\bup -d\b|"docker", "(?:run|create)"|"run", "-d"|"up", "-d"'
                    r'|\b_compose_up\(|\bboot\(|\b_run_container\(')
NOTES = re.compile(r"\bnote_image\(|\bnote_compose_images\(|\bran_image\(")
HELPER = "a helper: STARTS names it, so each of its callers notes what it starts, or is exempt"
BUILDS = "builds and checks a computer's images on a builder, which no run deploys"
DISKS = "makes and boots a computer's disks on the composing machine, which no run deploys"
EXEMPT = {
    "a2a_agent/a2a_agent.py:A2AAgent._run_container": HELPER,
    "env/envs/computer/utils/boot.py:boot": HELPER,
    "providers/env_providers/env_gateway_provider.py:EnvironmentGatewayProvider._compose_up": HELPER,
    "a2a_agent/a2a_agent.py:A2AAgent._dind_setup_script": "starts the Docker daemon an agent's own containers use, "
                                                          "from the image its code names",
    "providers/env_providers/env_computer_provider.py:EnvironmentComputerProvider.reboot": "boots the computer again "
        "from the image its record pins, which its deploy noted",
    "env/envs/computer/utils/probing.py:_probe": "probes a build at its put, which no run deploys",
    "env/envs/computer/utils/builder.py:LocalBuilder.installed": BUILDS,
    "env/envs/computer/utils/builder.py:VmBuilder.written": BUILDS,
    "env/envs/computer/utils/builder.py:_resolver": BUILDS,
    "env/envs/computer/utils/builder.py:_runs_here": BUILDS,
    "env/envs/computer/utils/android_emulator.py:exported_base": BUILDS,
    "env/envs/computer/utils/android_emulator.py:install_packages": BUILDS,
    "env/envs/computer/utils/android_emulator.py:prepared": BUILDS,
    "env/envs/computer/utils/android_emulator.py:resolve_wheels": BUILDS,
    "env/envs/computer/utils/android_emulator.py:unpack_deb": BUILDS,
    "env/envs/computer/utils/thin_disk.py:compose": DISKS,
    "env/envs/computer/utils/thin_disk.py:converted": DISKS,
    "env/envs/computer/utils/thin_disk.py:launched": DISKS,
    "env/envs/computer/utils/thin_disk.py:pack": DISKS,
    "store/image_store/local_registry_image_store.py:LocalRegistryImageStore._run_registry": "starts this machine's "
        "registry, the image store",
    "task_step/task_steps/install_agent.py:InstallAgentTaskStep._read_install_extension": "runs an agent's image "
        "briefly to read its card; what it installs runs in a deployment that notes its own",
}


def _code_lines(source: str, tree: ast.AST) -> list[str]:
    """``source``'s lines with its comments and docstrings blanked."""
    lines = source.splitlines()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            for line in range(body[0].lineno - 1, body[0].end_lineno):
                lines[line] = ""
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col]
    return lines


def _functions(source: str) -> Iterator[tuple[str, str]]:
    """Each function in ``source`` by its qualified name, with its own code: its lines but those of the functions and
    classes it defines, comments and docstrings blanked."""
    tree = ast.parse(source)
    lines = _code_lines(source, tree)

    def visit(node: ast.AST, prefix: str) -> Iterator[tuple[str, str]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    own = set(range(child.lineno, child.end_lineno + 1))
                    for inner in ast.walk(child):
                        if inner is not child and isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            own -= set(range(inner.lineno, inner.end_lineno + 1))
                    yield name, "\n".join(lines[line - 1] for line in sorted(own))
                yield from visit(child, f"{name}.")
            else:
                yield from visit(child, prefix)

    yield from visit(tree, "")


def _starts_unnoted(code: str) -> bool:
    return bool(STARTS.search(code)) and not NOTES.search(code)


def test_every_function_that_starts_a_container_notes_its_image_or_says_why_not():
    unnoted = sorted(f"{rel}:{name}" for path in SRC.rglob("*.py")
                     if not (rel := path.relative_to(SRC).as_posix()).startswith(PROVIDERS)
                     for name, code in _functions(path.read_text()) if _starts_unnoted(code))

    assert unnoted == sorted(EXEMPT), (
        "A function that starts a container notes its image with images.note_image (or note_compose_images, or "
        "deployed.ran_image) once it's recorded, or is in EXEMPT with why no run deploys it, or, for a helper, with its "
        f"name added to STARTS. Not exempt: {sorted(set(unnoted) - set(EXEMPT))}; "
        f"exempt but noting or starting none: {sorted(set(EXEMPT) - set(unnoted))}")


@pytest.mark.parametrize("source", [
    "await provider.create_container(image_name=name)", "await sandbox.exec_script(f'docker run -d {image}')",
    'await sandbox.exec_with_output("sudo", "docker", "run", image)', 'docker("run", "-d", "--name", name)',
    'await sandbox.exec_script(f"cd {app} && {compose} up -d {service}")', 'cmd = f"docker create --name {name} {image}"',
    'await sandbox.exec_with_output("sudo", *argv, "up", "-d")', "await provider.reset_container(sandbox)",
    "await gw._compose_up(sandbox, args)", "booted = await boot(provider, image=image)",
])
def test_the_guard_sees_each_way_of_starting_a_container(source):
    assert _starts_unnoted(source)
    assert not _starts_unnoted(f"{source}\nawait note_image(sandbox, 'x', asked(name))")


def test_a_function_is_held_to_its_own_code_not_its_docstring_its_comments_or_the_functions_it_defines():
    source = '''
def outer():
    """Starts nothing: docker run is only named here."""
    # nor here: docker run
    async def inner():
        await provider.create_container(image_name="x")
    return inner
'''
    assert [name for name, code in _functions(source) if _starts_unnoted(code)] == ["outer.inner"]
