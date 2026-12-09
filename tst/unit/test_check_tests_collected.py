"""The CI check in ``.github/scripts/check_tests_collected.py``: every test file runs in some job."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "check_tests_collected.py"

WORKFLOW = """\
jobs:
  unit:
    steps:
      - run: |
          python -m pytest tst/unit -n auto \\
            --ignore=tst/unit/skipped
  other:
    steps:
      - run: python -m pytest tst/other && echo done
"""


def _tree(tmp_path: Path, files: list[str]) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(WORKFLOW)
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\npython_files = ["*_test.py"]\n')
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return tmp_path


def _check(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True)


def test_passes_when_every_test_file_is_under_a_job_path(tmp_path):
    root = _tree(tmp_path, ["tst/unit/a_test.py", "tst/other/deep/b_test.py", "tst/unit/conftest.py", "tst/data/x.py"])
    assert _check(root).returncode == 0


def test_names_a_directory_no_job_runs(tmp_path):
    root = _tree(tmp_path, ["tst/unit/a_test.py", "tst/env/gateway/c_test.py"])
    result = _check(root)
    assert result.returncode == 1
    assert "tst/env/gateway/c_test.py" in result.stdout
    assert "tst/unit/a_test.py" not in result.stdout
    assert "Add the directory" in result.stdout


def test_an_ignored_path_counts_as_not_collected(tmp_path):
    root = _tree(tmp_path, ["tst/unit/skipped/d_test.py"])
    assert "tst/unit/skipped/d_test.py" in _check(root).stdout


def test_a_package_tests_directory_is_covered_too(tmp_path):
    root = _tree(tmp_path, ["packages/p/tests/e_test.py"])
    assert "packages/p/tests/e_test.py" in _check(root).stdout


def test_an_option_value_is_not_a_test_path(tmp_path):
    root = _tree(tmp_path, ["tst/unit/a_test.py", "tst/env/b_test.py"])
    (root / ".github" / "workflows" / "ci.yml").write_text("jobs:\n  u:\n    steps:\n      - run: pytest --rootdir . tst/unit\n")
    assert "tst/env/b_test.py" in _check(root).stdout


def test_an_ignore_glob_counts_as_not_collected(tmp_path):
    root = _tree(tmp_path, ["tst/other/f_test.py"])
    (root / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  u:\n    steps:\n      - run: .venv/bin/pytest tst/other --ignore-glob 'tst/other/f_*'\n"
    )
    assert "tst/other/f_test.py" in _check(root).stdout
