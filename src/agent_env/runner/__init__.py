"""Run dispatch: the seam between "run this task" and ``Task.run()``."""

from agent_env.runner.runner import KEEP_KEY, RunHandle, RunRecord, Runner, RunStatus, run_outcome

__all__ = [
    "KEEP_KEY", "RunHandle", "RunRecord", "Runner", "RunStatus", "run_outcome", "LocalRunner", "get_runner",
    "prepare_run",
]


def __getattr__(name: str):
    # Lazy so importing the package does not pull the store/config chain.
    if name == "LocalRunner":
        from agent_env.runner.local_runner import LocalRunner
        return LocalRunner
    if name == "prepare_run":
        from agent_env.runner.prepare import prepare_run
        return prepare_run
    if name == "get_runner":
        from agent_env.config import get_config
        return get_config().get_runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
