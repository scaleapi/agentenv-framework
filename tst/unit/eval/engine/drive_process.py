"""``drive`` in a process of its own, for the signal tests: two tasks of two replicas, two at a time, on a fake runner
whose runs last until cancelled, ignoring the cancel when asked. It touches ``started`` in the folder it's given once
two runs are in flight and ``cancelling`` once a signal has reached it, then prints how it ended. It takes Ctrl-C back
first, as a command run from a terminal has it: a test runner started as a background job, as some CI is, passes its
children SIGINT ignored, which ``drive`` leaves ignored.

    python -m tst.unit.eval.engine.drive_process FOLDER IGNORE_CANCEL
"""

import json
import signal
import sys
from pathlib import Path

from agent_env.eval.engine import EvalDriver, EventKind, drive
from tst.unit.eval.engine.helpers import FakeRunner, request, task


def main(folder: Path, ignore_cancel: bool) -> None:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    runner = FakeRunner(polls=None, ignore_cancel=ignore_cancel)
    EvalDriver.POLL_SECONDS = 0.01

    def mark(event):
        if event.kind is EventKind.SUBMITTED and len(runner.submitted) == 2:
            (folder / "started").touch()
        elif event.kind is EventKind.CANCELLING:
            (folder / "cancelling").touch()

    run = drive(request(task("tasks/a"), task("tasks/b"), k=2, max_concurrency=2), runner, on_event=mark)
    print(json.dumps({"instance_id": run.instance_id, "status": str(run.status), "signum": run.signum,
                      "cancelled": runner.cancelled, "torn_down": runner.torn_down, "stopped": runner.stopped}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] == "1")
