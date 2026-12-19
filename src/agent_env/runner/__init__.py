"""Run dispatch: the seam between "run this task" and ``Task.run()``."""

from agent_env.runner.runner import KEEP_KEY, RunHandle, RunRecord, Runner, RunStatus, run_outcome

__all__ = ["KEEP_KEY", "RunHandle", "RunRecord", "Runner", "RunStatus", "run_outcome", "LocalRunner", "get_runner",
           "RunExecutionResult", "execute_run", "cancel_waiting_run", "seed_context", "teardown_and_log"]


def __getattr__(name: str):
    # Lazy so importing the package does not pull the store/config chain.
    if name in ("RunExecutionResult", "execute_run", "cancel_waiting_run", "seed_context", "teardown_and_log"):
        from agent_env.runner import execution
        return getattr(execution, name)
    if name == "LocalRunner":
        from agent_env.runner.local_runner import LocalRunner
        return LocalRunner
    if name == "get_runner":
        from agent_env.config import get_runner
        return get_runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
