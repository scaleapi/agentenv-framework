"""The file-times build (build.sh --file-times), which Hermes tuned's image runs: file times on the universe's clock
for a program started with AGENTENV_FILE_TIMES=1, real on disk, and real for every other program and in the default
build."""
import pytest

ON_THE_CLOCK = {"date": "universe", "stat": "universe", "ls": "universe", "find_newer_than_a_minute_ago": 1,
                "find_newer_than_in_a_minute": 0, "touch_d": "chosen", "cp_p": "chosen", "py_stat": "universe",
                "py_lstat": "universe", "py_fstat": "universe", "py_scandir": "universe", "py_pathlib": "universe",
                "py_utime": "chosen", "node_stat": "universe", "node_lstat": "universe", "java_nio": "universe",
                "java_io": "universe"}


@pytest.fixture(scope="module")
def r(gate):
    return gate("filetimes")


def test_a_marked_program_reads_and_sets_file_times_on_the_universes_clock_and_the_disk_keeps_real_ones(r):
    assert r["marked"]["rc"] == 0, r["marked"]
    assert r["marked"]["lines"] == ON_THE_CLOCK, r
    assert r["disk"] == {"new": "real", "set": "chosen_on_real_time", "copied": "chosen_on_real_time",
                         "utimed": "chosen_on_real_time"}, r


def test_file_times_stay_real_without_the_marker_and_in_the_default_build(r):
    """The date is the universe's in both: only the file times differ from the marked program's."""
    real = {**dict.fromkeys(ON_THE_CLOCK, "real"), "date": "universe", "find_newer_than_a_minute_ago": 1,
            "find_newer_than_in_a_minute": 1, "touch_d": "chosen", "cp_p": "chosen", "py_utime": "chosen"}

    for run in ("unmarked", "default_build_marked"):
        assert r[run]["rc"] == 0, r[run]
        assert r[run]["lines"] == real, (run, r)
