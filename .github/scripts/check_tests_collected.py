"""Fail when a test file is collected by no CI job.

A test file is every file under ``tst/`` and ``packages/*/tests`` that matches pytest's
``python_files`` (read from pyproject.toml, else pytest's default). It counts as collected when
a ``pytest`` command in a ``.github/workflows/*.yml`` ``run:`` block names it or a directory
above it, and that same command does not ``--ignore`` or ``--ignore-glob`` it. ``-k``, ``-m`` and
``--deselect`` filters are not modelled. Run it from anywhere:
``python .github/scripts/check_tests_collected.py [repo_root]``.
"""

from __future__ import annotations

import fnmatch
import shlex
import sys
import tomllib
from pathlib import Path

import yaml

DEFAULT_PYTHON_FILES = ["test_*.py", "*_test.py"]
TEST_ROOTS = ["tst", "packages/*/tests"]
# Files that match python_files but are fixtures, not tests. Each needs a reason.
NOT_TESTS = {
    "tst/data/test_outcome_verifier.py": "verifier script that integration tests upload into a sandbox",
}
COMMAND_END = {"&&", "||", ";", "|"}
# pytest options whose value follows as its own token, so the value is never a test path.
VALUE_OPTIONS = {
    "-c", "-k", "-m", "-n", "-o", "-p", "--basetemp", "--confcutdir", "--deselect", "--dist", "--durations",
    "--junitxml", "--junit-xml", "--maxfail", "--override-ini", "--rootdir", "--timeout", "-W",
}


def python_files(root: Path) -> list[str]:
    config = tomllib.loads((root / "pyproject.toml").read_text())
    return config.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("python_files", DEFAULT_PYTHON_FILES)


def run_blocks(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "run" and isinstance(value, str):
                yield value
            else:
                yield from run_blocks(value)
    elif isinstance(node, list):
        for item in node:
            yield from run_blocks(item)


def pytest_invocations(root: Path) -> list[tuple[list[Path], list[Path]]]:
    """One (paths, ignores) pair per ``pytest`` command in the workflows."""
    found = []
    for workflow in sorted((root / ".github" / "workflows").glob("*.yml")):
        for block in run_blocks(yaml.safe_load(workflow.read_text())):
            try:
                tokens = shlex.split(block.replace("\\\n", " "), comments=True)
            except ValueError as error:
                raise SystemExit(f"tests collected: cannot parse a run: block in {workflow.name}: {error}")
            for start, token in enumerate(tokens):
                if _is_pytest(token):
                    found.append(_arguments(root, tokens[start + 1 :]))
    return found


def _is_pytest(token: str) -> bool:
    return token == "pytest" or token.endswith("/pytest")


def _arguments(root: Path, tokens: list[str]) -> tuple[list[Path], list[Path]]:
    paths, ignores = [], []
    pending = None
    for token in tokens:
        if token in COMMAND_END or _is_pytest(token):
            break
        if pending in ("--ignore", "--ignore-glob"):
            ignores += _matches(root, token)
        elif pending is None and token in {"--ignore", "--ignore-glob"} | VALUE_OPTIONS:
            pending = token
            continue
        elif token.startswith(("--ignore=", "--ignore-glob=")):
            ignores += _matches(root, token.split("=", 1)[1])
        elif pending is None and not token.startswith("-") and (root / token).exists():
            paths.append(root / token)
        pending = None
    return paths, ignores


def _matches(root: Path, pattern: str) -> list[Path]:
    return list(root.glob(pattern)) or [root / pattern]


def _under(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def test_files(root: Path) -> list[Path]:
    patterns = python_files(root)
    files = []
    for pattern in TEST_ROOTS:
        for base in root.glob(pattern):
            files += [
                path
                for path in base.rglob("*.py")
                if any(fnmatch.fnmatch(path.name, glob) for glob in patterns)
                and "__pycache__" not in path.parts
                and path.relative_to(root).as_posix() not in NOT_TESTS
            ]
    return sorted(files)


def orphans(root: Path) -> list[Path]:
    invocations = pytest_invocations(root)
    return [
        file
        for file in test_files(root)
        if not any(
            any(_under(file, path) for path in paths) and not any(_under(file, ignore) for ignore in ignores)
            for paths, ignores in invocations
        )
    ]


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
    missing = orphans(root)
    if not missing:
        print("tests collected: every test file is collected by a CI job")
        return 0
    print(f"tests collected: {len(missing)} test file(s) run in no CI job:")
    for file in missing:
        print(f"  {file.relative_to(root).as_posix()}")
    print(
        "Add the directory to the pytest paths of a job in .github/workflows/ (the unit job in "
        "local-backends.yml for a hermetic test), or, for a file that is a fixture and not a test, "
        "add it with a reason to NOT_TESTS in .github/scripts/check_tests_collected.py."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
