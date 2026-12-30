"""An agent's recorded atif/1 runs (``tst/data/<agent>_atif``), recorded through its image on the pinned CLI with
atif/1 prescribed: each scenario's turns as the agent served them, its native events, its aux log and its turn
context, replayed through its adapter as the SDK ran it live; and the checks every agent's recorded runs share."""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentenv_protocol.atif import KitResult, RecordedTask, check_adapter

#: The bundled agents whose card offers atif/1 beside native, which ``tst/unit/agents/test_trajectory_formats.py`` holds
#: each card to, each with its recorded runs.
SERVES_ATIF = frozenset({"antigravity", "browser-use", "claude-code", "codex", "gemini", "grok-build", "hermes",
                         "letta-code", "muse-code", "opencode", "openhands", "pi", "prime-agent", "proxy", "pydantic-ai"})


class Recordings:
    """The recordings in ``folder``, replayed through ``adapter``. ``aux`` turns a fixture's aux entry into the one the
    agent fed, ``expected`` a checked-in document into the one a replay writes, and ``saved`` the other way, for an
    agent whose fixtures keep what every run shares, its tools say, in files of their own."""

    def __init__(self, folder: Path, adapter: type, *, aux: Callable[[dict], dict] = lambda entry: entry,
                 expected: Callable[[dict], dict] = lambda document: document,
                 saved: Callable[[dict], dict] = lambda document: document) -> None:
        self.folder, self.adapter = folder, adapter
        self._aux, self._expected, self._saved = aux, expected, saved
        self.scenarios = sorted(path.stem for path in folder.glob("*.json") if not path.name.endswith(".expected.json"))

    def data(self, scenario: str) -> dict:
        return json.loads((self.folder / f"{scenario}.json").read_text())

    def recorded(self, scenario: str) -> tuple[list[RecordedTask], list[dict | None]]:
        """The scenario's turns as recorded tasks, and the usage each turn reported."""
        turns = self.data(scenario)["turns"]
        return ([RecordedTask.from_served(turn["turn"], turn["native"], [self._aux(entry) for entry in turn["aux"]])
                 for turn in turns], [turn["usage"] for turn in turns])

    def served_tasks(self, scenario: str) -> list[dict[str, Any]]:
        """The scenario's turns as ``convert`` takes them: each ``{turn, native, aux}``, its aux as the agent fed it."""
        return [{"turn": turn["turn"], "native": turn["native"], "aux": [self._aux(entry) for entry in turn["aux"]]}
                for turn in self.data(scenario)["turns"]]

    def expected(self, scenario: str) -> dict:
        return self._expected(json.loads((self.folder / f"{scenario}.expected.json").read_text()))

    def replay(self, scenario: str) -> KitResult:
        return check_adapter(self.adapter, self.recorded(scenario)[0])

    def check(self, scenario: str) -> None:
        """The scenario replays to its checked-in document under the live rule."""
        check_adapter(self.adapter, self.recorded(scenario)[0], expected=self.expected(scenario)).raise_for_errors()

    def regenerate(self) -> None:
        """Write each scenario's expected document again, after an intended change."""
        for scenario in self.scenarios:
            run = self.replay(scenario)
            run.raise_for_errors()
            document = self._saved(run.document)
            (self.folder / f"{scenario}.expected.json").write_text(json.dumps(document, indent=1, ensure_ascii=False)
                                                                  + "\n")
            print("wrote", scenario)


def trajectories(document: dict) -> list[dict]:
    """The document's own trajectory and each embedded sub-agent's."""
    return [document, *(document.get("subagent_trajectories") or [])]


def agent_steps(trajectory: dict) -> list[dict]:
    return [step for step in trajectory["steps"] if step["source"] == "agent"]


def assert_steps_sum_to_reported_usage(document: dict, usage: list[dict | None]) -> None:
    """The copy's totals are the turns' reported usage, and its cost theirs when every turn reported one."""
    final, reported = document["final_metrics"], [turn or {} for turn in usage]
    for metric, field in (("total_prompt_tokens", "input_tokens"), ("total_completion_tokens", "output_tokens"),
                          ("total_cached_tokens", "cache_read_tokens")):
        total = sum(turn.get(field) or 0 for turn in reported)
        assert final.get(metric, 0) == total, (metric, final.get(metric), total)
    if all(turn.get("cost_usd") is not None for turn in reported):
        assert math.isclose(final["total_cost_usd"], sum(turn["cost_usd"] for turn in reported))


def assert_every_model_call_has_its_time_and_usage(document: dict, *, model: bool = True) -> None:
    """Each step that made a model call, a sub-agent's included, has its time, its completion tokens and, with
    ``model``, the model it called."""
    for trajectory in trajectories(document):
        for step in agent_steps(trajectory):
            if step.get("llm_call_count") != 0:
                assert step.get("timestamp") and "completion_tokens" in step.get("metrics", {}), step["step_id"]
                assert not model or step.get("model_name"), step["step_id"]


def assert_every_call_has_its_result(document: dict) -> None:
    for trajectory in trajectories(document):
        for step in agent_steps(trajectory):
            answered = {result["source_call_id"] for result in (step.get("observation") or {}).get("results") or ()}
            assert {call["tool_call_id"] for call in step.get("tool_calls") or ()} <= answered, step["step_id"]


def images(document: dict) -> list[dict[str, Any]]:
    """Every image the document's results hold, a sub-agent's included."""
    return [part for trajectory in trajectories(document) for step in agent_steps(trajectory)
            for result in (step.get("observation") or {}).get("results") or ()
            for part in (result.get("content") if isinstance(result.get("content"), list) else ())
            if isinstance(part, dict) and part.get("type") == "image"]


@dataclass(frozen=True)
class Served:
    """One recorded scenario as ``convert`` takes it: its tasks, each ``{turn, native, aux}`` with the aux as the agent
    fed it, and the document the agent served live."""

    scenario: str
    tasks: list[dict[str, Any]]
    document: dict[str, Any]


_SERVED = """
import json, sys
recordings = __import__(sys.argv[1], fromlist=["RECORDINGS"]).RECORDINGS
json.dump([{"scenario": scenario, "document": recordings.expected(scenario), "tasks": recordings.served_tasks(scenario)}
           for scenario in recordings.scenarios], sys.stdout)
"""


def served(agent: str) -> list[Served]:
    """The agent's recorded scenarios (``tst/data/<agent>_atif``), read in a process of their own: its recorded tests
    import the agent's modules by the bare names its image uses, which collide with another agent's in one process."""
    return [Served(**item) for item in _in_own_process(_SERVED, agent)]


@dataclass(frozen=True)
class Replayed:
    """One recorded scenario replayed through its agent's adapter: the document a run stores, and its media by path."""

    scenario: str
    document: dict[str, Any]
    media: dict[str, bytes]


_REPLAYED = """
import base64, json, sys
recordings = __import__(sys.argv[1], fromlist=["RECORDINGS"]).RECORDINGS
replays = {scenario: recordings.replay(scenario) for scenario in recordings.scenarios}
json.dump([{"scenario": scenario, "document": run.document,
            "media": {path: base64.b64encode(data).decode() for path, data in run.media.items()}}
           for scenario, run in replays.items()], sys.stdout)
"""


def replayed(agent: str) -> list[Replayed]:
    """The agent's recorded scenarios replayed as ``served`` reads them, in a process of their own, with their media."""
    return [Replayed(scenario=item["scenario"], document=item["document"],
                     media={path: base64.b64decode(data) for path, data in item["media"].items()})
            for item in _in_own_process(_REPLAYED, agent)]


def _in_own_process(script: str, agent: str) -> Any:
    package = agent.replace("-", "_")
    done = subprocess.run([sys.executable, "-c", script, f"tst.unit.agents.{package}.test_{package}_atif_recorded"],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)
