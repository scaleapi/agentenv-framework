"""start_computer_recording and end_computer_recording against a deployed env standing in for a driver: the grant
it's handed, the artifact its uploaded segments and manifest become, what's registered when the driver forgot the
recording, what a run left open registered at teardown from its namespace, with the manifest its env uploaded
ending it, and a long recording registered off the event loop."""

from __future__ import annotations

import asyncio
import json

import pytest
from agentenv_protocol.computer.card import COMPUTER_RECORDING

from agent_env.artifact import Artifact
from agent_env.artifact.store import get_artifact_store
from agent_env.config import set_object_store
from agent_env.store.base import GrantUnavailableError
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps import computer_recording as recording_steps
from agent_env.task_step.task_steps.computer_recording import (
    RECORDINGS_KEY,
    EndComputerRecordingTaskStep,
    StartComputerRecordingTaskStep,
)
from agent_env.task_step.task_steps.reset_env import ResetEnvTaskStep
from tst.util.granting_object_store import GrantingObjectStore
from tst.util.loop_turns import LoopTurns

_CARD = {"name": "desktop", "capabilities": {"extensions": [{"uri": COMPUTER_RECORDING, "params": {
    "max_duration_s": 3600, "max_segment_s": 300, "max_concurrent": 2,
    "methods": {"start": {"method": "POST"}, "end": {"method": "POST"}}}}]}}


class _Computer:
    """A deployed env whose driver records: an end uploads one segment and the manifest under its grant, and end_all
    under the grant the recording started with, or leaves the segment out when ``drop_last``; it ``forgets`` the
    recording or ``garbles`` its manifest."""

    def __init__(self, store, env_id: str = "desktop", forgets: bool = False, garbles: bool = False,
                 drop_last: bool = False) -> None:
        self.env_id, self.environment_card, self.sandbox_type, self.metadata = env_id, _CARD, "local", None
        self.store, self.forgets, self.garbles, self.drop_last = store, forgets, garbles, drop_last
        self.calls: list[tuple[str, dict]] = []
        self.started: set[str] = set()
        self.manifest: dict = {}  # what else its manifest says, as a driver's own does

    async def invoke(self, uri, method, params=None, **_):
        assert uri == COMPUTER_RECORDING
        self.calls.append((method, params))
        if method == "start":
            if params["request_id"] not in self.started:  # a repeated request_id joins the first recording
                self.started.add(params["request_id"])
                self.root = params["upload"]["root_path"]
                self.store.put(f"{self.root}/rec-1/0000.mp4", b"mp4-0", content_type="video/mp4")
            return {"recording_id": "rec-1", "started_at": "2026-10-27T10:00:00.000Z", "format": "video/mp4"}
        if self.forgets:
            raise RuntimeError("400 invalid_argument: there is no recording 'rec-1' on this computer")
        if self.garbles:
            return {"recording_id": "rec-1", "segments": "all of them"}
        if method == "end_all" and not self.started:
            return {"manifests": []}
        root = (params.get("upload") or {}).get("root_path", self.root)
        segments = [{"index": 0, "path": "rec-1/0000.mp4", "uploaded": True},
                    {"index": 1, "path": "rec-1/0001.mp4", "uploaded": not self.drop_last}]
        if not self.drop_last:
            self.store.put(f"{root}/rec-1/0001.mp4", b"mp4-1", content_type="video/mp4")
        manifest = {"recording_id": "rec-1", "ended_by": params["reason"], "segments": segments, **self.manifest}
        self.store.put(f"{root}/rec-1/manifest.json", json.dumps(manifest).encode(), content_type="application/json")
        return {"manifests": [manifest]} if method == "end_all" else manifest


@pytest.fixture
def store(local_stores, tmp_path):
    granting = GrantingObjectStore(str(tmp_path / "objects"))
    set_object_store(granting)
    return granting


def _context(*envs) -> TaskStepContext:
    return TaskStepContext(instance_id="run-1", deployed_envs=list(envs), metadata={})


def _start(name: str = "desk", env_id: str = "desktop", **kwargs) -> StartComputerRecordingTaskStep:
    return StartComputerRecordingTaskStep(id=f"start-{name}", version=None, env_id=env_id, name=name, **kwargs)


def _end(name: str = "desk", **kwargs) -> EndComputerRecordingTaskStep:
    return EndComputerRecordingTaskStep(id=f"end-{name}", version=None, name=name, **kwargs)


@pytest.mark.asyncio
async def test_a_recording_is_started_with_a_grant_and_registered_with_its_manifest_at_end(store):
    computer = _Computer(store)
    context = await _start(fps=5).execute(_context(computer))
    started = dict(context.metadata[RECORDINGS_KEY]["desk"])
    context = await _end().execute(context)
    entry = context.metadata[RECORDINGS_KEY]["desk"]

    (_, start), (_, end) = computer.calls
    assert start["request_id"] == "run-1:start-desk" and start["fps"] == 5 and start["cursor"] is True
    assert "/agentenv-recordings/" in started["namespace"] and started["state"] == "open"
    assert end["upload"]["root_path"] == start["upload"]["root_path"] and end["reason"] == "end"
    assert (entry["state"], entry["ended_by"], entry["segments"], entry["missing_segments"]) == ("ended", "end", 2, 0)
    universe = Artifact.get(entry["artifact"]["id"], version=entry["artifact"]["version"])
    assert sorted(universe.file_artifact_ids) == ["manifest.json", "rec-1-0000.mp4", "rec-1-0001.mp4"]
    segment = Artifact.get(universe.file_artifact_ids["rec-1-0001.mp4"])
    assert segment.object_url.endswith("/rec-1/0001.mp4") and store.get(segment.object_url) == b"mp4-1"
    assert b'"ended_by": "end"' in store.get(Artifact.get(universe.file_artifact_ids["manifest.json"]).object_url)


@pytest.mark.asyncio
async def test_a_segment_the_driver_couldnt_upload_is_left_out_and_counted(store):
    context = await _start().execute(_context(_Computer(store, drop_last=True)))
    entry = (await _end().execute(context)).metadata[RECORDINGS_KEY]["desk"]
    universe = Artifact.get(entry["artifact"]["id"])
    assert (entry["segments"], entry["missing_segments"]) == (1, 1)
    assert sorted(universe.file_artifact_ids) == ["manifest.json", "rec-1-0000.mp4"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault, error", [("forgets", "no recording 'rec-1'"), ("garbles", "ValidationError")])
async def test_a_recording_the_driver_forgot_or_garbled_is_registered_from_its_namespace(store, fault, error):
    context = await _start().execute(_context(_Computer(store, **{fault: True})))
    entry = (await _end().execute(context)).metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "ended" and entry["ended_by"] == "error" and error in entry["error"]
    assert sorted(Artifact.get(entry["artifact"]["id"]).file_artifact_ids) == ["manifest.json", "rec-1-0000.mp4"]


@pytest.mark.asyncio
async def test_a_store_whose_grants_dont_reach_the_sandbox_fails_the_start_best_effort_or_fatally(store):
    computer = _Computer(store)
    computer.sandbox_type = "modal"
    context = await _start().execute(_context(computer))
    entry = context.metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "failed" and "reaches env desktop's sandbox (modal)" in entry["error"]
    assert computer.calls == []
    await _end().execute(context)
    assert context.metadata[RECORDINGS_KEY]["desk"]["state"] == "failed"
    with pytest.raises(RuntimeError, match="issues no upload grant"):
        await _start(fail_task_on_error=True).execute(_context(computer))


@pytest.mark.asyncio
async def test_ending_a_recording_never_started_is_logged_or_fatal(store):
    context = await _end().execute(_context(_Computer(store)))
    assert RECORDINGS_KEY not in context.metadata
    with pytest.raises(RuntimeError, match="no recording named 'desk'"):
        await _end(fail_task_on_error=True).execute(context)


@pytest.mark.asyncio
async def test_a_fatal_end_raises_when_the_recording_couldnt_be_registered(store, monkeypatch):
    context = await _start().execute(_context(_Computer(store)))

    def broken(*args):
        raise RuntimeError("the document store is down")

    monkeypatch.setattr(recording_steps, "_register", broken)
    with pytest.raises(RuntimeError, match="didn't end: RuntimeError: the document store is down"):
        await _end(fail_task_on_error=True).execute(context)


@pytest.mark.asyncio
async def test_what_a_run_left_open_registers_from_its_namespace_with_the_manifest_its_env_uploaded_ending_it(store):
    desktop, other = _Computer(store), _Computer(store, env_id="other")
    context = _context(desktop, other)
    context = await _start("a").execute(context)
    context = await _start("b", env_id="other").execute(context)
    await ResetEnvTaskStep(id="reset", version=None, env_id="other").execute(context)
    recordings = context.metadata[RECORDINGS_KEY]
    assert recordings["b"]["state"] == "open" and [method for method, _ in other.calls] == ["start"]
    await desktop.invoke(COMPUTER_RECORDING, "end_all", {"reason": "teardown"})

    recording_steps.register_open_recordings(context)

    assert [(recordings[n]["state"], recordings[n]["ended_by"], recordings[n]["segments"]) for n in "ab"] == [
        ("ended", "teardown", 2), ("ended", "error", 1)]
    universe = Artifact.get(recordings["a"]["artifact"]["id"])
    assert sorted(universe.file_artifact_ids) == ["manifest.json", "rec-1-0000.mp4", "rec-1-0001.mp4"]


@pytest.mark.asyncio
async def test_ending_or_registering_one_envs_open_recordings_leaves_the_others(store):
    desktop, other, third = _Computer(store), _Computer(store, env_id="other"), _Computer(store, env_id="third")
    context = _context(desktop, other, third)
    for name, env_id in (("a", "desktop"), ("b", "other"), ("c", "third")):
        context = await _start(name, env_id=env_id).execute(context)
    recordings = context.metadata[RECORDINGS_KEY]

    await recording_steps.end_open_recordings(context, ["desktop"])
    recording_steps.register_open_recordings(context, ["other"])

    assert [(recordings[n]["state"], recordings[n].get("ended_by")) for n in "abc"] == [
        ("ended", "teardown"), ("ended", "error"), ("open", None)]
    (_, start), (method, end) = desktop.calls
    assert (method, end["reason"], end["upload"]["root_path"]) == ("end", "teardown", start["upload"]["root_path"])


def test_the_steps_round_trip_and_refuse_what_they_cant_run():
    start = _start(fps=5, max_edge=1280, cursor=False, fail_task_on_error=True)
    assert StartComputerRecordingTaskStep.from_dict(start.to_dict()).to_dict() == start.to_dict()
    assert "environment_name" not in start.to_dict()
    child = _start(environment_name="website-browser")
    assert StartComputerRecordingTaskStep.from_dict(child.to_dict()).environment_name == "website-browser"
    assert EndComputerRecordingTaskStep.from_dict(_end().to_dict()).to_dict() == _end().to_dict()
    assert StartComputerRecordingTaskStep.from_dict({"id": "s", "env_id": "e", "name": "n"}).fail_task_on_error is False
    with pytest.raises(ValueError, match="needs an env_id and a name"):
        _start(name="")
    with pytest.raises(ValueError, match="needs the name"):
        _end(name="")


class _ShortGrants(GrantingObjectStore):
    """A store whose credentials sign grants only as long as its grant lifetime."""

    def issue_upload_policy(self, prefix_url, *, max_object_bytes, expires_in):
        if expires_in > self.grant_lifetime_seconds:
            raise GrantUnavailableError(f"temporary credentials can't sign {expires_in} s")
        self.asked = expires_in
        return super().issue_upload_policy(prefix_url, max_object_bytes=max_object_bytes, expires_in=expires_in)


@pytest.mark.asyncio
async def test_a_store_that_cant_sign_for_the_whole_recording_grants_what_it_can(local_stores, tmp_path):
    short = _ShortGrants(str(tmp_path / "objects"))
    short.grant_lifetime_seconds = 1800
    set_object_store(short)
    context = await _start().execute(_context(_Computer(short)))
    assert context.metadata[RECORDINGS_KEY]["desk"]["state"] == "open" and short.asked == short.grant_lifetime_seconds


@pytest.mark.asyncio
async def test_recording_an_env_this_run_didnt_deploy_or_that_has_no_network_fails_the_start(store):
    context = await _start(env_id="elsewhere").execute(_context(_Computer(store)))
    assert "env 'elsewhere' isn't deployed in this run" in context.metadata[RECORDINGS_KEY]["desk"]["error"]
    closed = _Computer(store)
    closed.metadata = {"computer": {"network": {"mode": "allowlist"}}}
    context = await _start().execute(_context(closed))
    assert "deployed with no network, so its computer can't upload" in context.metadata[RECORDINGS_KEY]["desk"]["error"]
    assert closed.calls == []


@pytest.mark.asyncio
async def test_a_retried_start_joins_the_first_attempts_namespace_and_the_grant_budgets_early_rollovers(store):
    computer = _Computer(store)
    context = await _start().execute(_context(computer))
    first = context.metadata[RECORDINGS_KEY].pop("desk")
    context = await _start().execute(context)
    (_, one), (_, two) = computer.calls
    assert one["request_id"] == two["request_id"] and one["upload"]["root_path"] == two["upload"]["root_path"]
    assert context.metadata[RECORDINGS_KEY]["desk"]["namespace"] == first["namespace"]
    assert one["upload"]["max_objects"] == recording_steps.MAX_SEGMENTS + 1


@pytest.mark.asyncio
async def test_a_start_reusing_an_open_recordings_name_is_refused_and_leaves_it_alone(store):
    computer = _Computer(store)
    context = await _start().execute(_context(computer))
    opened = dict(context.metadata[RECORDINGS_KEY]["desk"])
    context = await _start(env_id="desktop").execute(context)
    assert context.metadata[RECORDINGS_KEY]["desk"] == opened and len(computer.calls) == 1
    with pytest.raises(RuntimeError, match="a recording named 'desk' is already open"):
        await _start(fail_task_on_error=True).execute(context)


@pytest.mark.asyncio
async def test_a_forgotten_recording_whose_namespace_cant_be_listed_is_marked_failed(store, monkeypatch):
    context = await _start().execute(_context(_Computer(store, forgets=True)))

    def unlisted(prefix):
        raise ConnectionError("the object store is down")

    monkeypatch.setattr(store, "list_at", unlisted)
    await _end().execute(context)
    entry = context.metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "failed" and "then ConnectionError: the object store is down" in entry["error"]


@pytest.mark.asyncio
async def test_a_recording_that_cant_be_registered_is_marked_and_the_rest_still_register(store, monkeypatch):
    context = _context(_Computer(store), _Computer(store, env_id="other"))
    context = await _start("a").execute(context)
    context = await _start("b", env_id="other").execute(context)
    real = recording_steps._register

    def broken(context, name, namespace, manifest):
        if name == "a":
            raise RuntimeError("the document store is down")
        return real(context, name, namespace, manifest)

    monkeypatch.setattr(recording_steps, "_register", broken)
    recording_steps.register_open_recordings(context)
    recordings = context.metadata[RECORDINGS_KEY]
    assert (recordings["a"]["state"], recordings["b"]["state"]) == ("failed", "ended")
    assert recordings["a"]["error"] == "RuntimeError: the document store is down"


class _Gateway(_Computer):
    """A gateway env whose child env ``website-browser`` records, and whose own card declares no recording."""

    def __init__(self, store) -> None:
        super().__init__(store, env_id="shop")
        self.environment_card = {"name": "shop", "capabilities": {"extensions": []},
                                 "children_environments": [{**_CARD, "name": "website-browser"}]}
        self.children: list = []

    def get_child_env_card(self, environment_name):
        return next((c for c in self.environment_card["children_environments"] if c["name"] == environment_name), None)

    async def invoke(self, uri, method, params=None, *, environment_name=None, **kwargs):
        self.children.append(environment_name)
        return await super().invoke(uri, method, params, **kwargs)


@pytest.mark.asyncio
async def test_a_child_env_is_recorded_through_its_own_card_from_start_to_end(store):
    gateway = _Gateway(store)
    context = await _start(env_id="shop", environment_name="website-browser").execute(_context(gateway))
    assert context.metadata[RECORDINGS_KEY]["desk"]["environment_name"] == "website-browser"
    entry = (await _end().execute(context)).metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "ended" and gateway.children == ["website-browser", "website-browser"]
    (_, start), (_, end) = gateway.calls
    assert start["upload"]["root_path"] == end["upload"]["root_path"]


@pytest.mark.asyncio
@pytest.mark.parametrize("children", [[{"name": "website-browser", "capabilities": {"extensions": []}}], []])
async def test_a_child_env_that_declares_no_recording_fails_the_start_saying_so(store, children):
    """A browser without a recorder, as each stage's first website browser was: its card has no recording, or there's no
    card for it at all."""
    gateway = _Gateway(store)
    gateway.environment_card["children_environments"] = children
    context = await _start(env_id="shop", environment_name="website-browser").execute(_context(gateway))
    entry = context.metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "failed" and gateway.calls == []
    assert entry["error"].startswith(
        f"EnvCapabilityUnsupported: env 'shop' child env 'website-browser' does not offer 'start' on {COMPUTER_RECORDING}")


@pytest.mark.asyncio
async def test_a_start_without_a_child_env_reads_the_envs_own_card_as_before(store):
    context = await _start(env_id="shop").execute(_context(_Gateway(store)))
    entry = context.metadata[RECORDINGS_KEY]["desk"]
    assert entry["state"] == "failed"  # its own card declares no recording
    assert entry["error"].startswith("EnvCapabilityUnsupported: env 'shop' does not offer 'start' on ")
    context = await _start().execute(_context(_Computer(store)))
    assert "environment_name" not in context.metadata[RECORDINGS_KEY]["desk"]


_ANNOTATING = {**_CARD, "capabilities": {"extensions": [{**_CARD["capabilities"]["extensions"][0], "params": {
    **_CARD["capabilities"]["extensions"][0]["params"], "annotate": {"options": []}}}]}}


@pytest.mark.asyncio
async def test_a_recording_draws_its_inputs_unless_its_annotation_settings_turn_it_off(store):
    on, off = _Computer(store), _Computer(store)
    on.environment_card = off.environment_card = _ANNOTATING
    started = (await _start().execute(_context(on))).metadata[RECORDINGS_KEY]["desk"]
    plain = (await _start("plain", annotation_settings={"is_enabled": False}).execute(_context(off))).metadata[
        RECORDINGS_KEY]["plain"]

    [(_, annotated)], [(_, unannotated)] = on.calls, off.calls
    assert annotated["annotate"] == {} and started["annotated"] is True
    assert "annotate" not in unannotated and plain["annotated"] is False


@pytest.mark.asyncio
async def test_a_driver_that_cant_draw_inputs_is_recorded_plain_with_a_warning_even_when_its_failures_are_fatal(
        store, caplog):
    """A computer composed before agent-env drew inputs lists no annotate on its card."""
    computer = _Computer(store)
    with caplog.at_level("WARNING"):
        context = await _start(fail_task_on_error=True).execute(_context(computer))
    entry = context.metadata[RECORDINGS_KEY]["desk"]

    [(_, started)] = computer.calls
    assert entry["state"] == "open" and entry["annotated"] is False and "annotate" not in started
    assert "can't draw inputs" in caplog.text and "recording it plain" in caplog.text


def test_annotation_settings_round_trip_only_when_set_and_take_a_boolean_is_enabled():
    off = _start(annotation_settings={"is_enabled": False})
    assert StartComputerRecordingTaskStep.from_dict(off.to_dict()).annotation_settings == {"is_enabled": False}
    assert not off.annotates and _start().annotates and _start(annotation_settings={}).annotates
    assert "annotation_settings" not in _start().to_dict()
    for settings, problem in (({"is_enabled": "no"}, "is_enabled: input should be a valid boolean"),
                              ({"marks": []}, "it takes is_enabled, not 'marks'"), (True, "is an object of options"),
                              (False, "is an object of options"), ("", "is an object of options")):
        with pytest.raises(ValueError, match=problem):
            _start(annotation_settings=settings)


@pytest.mark.parametrize("manifest, annotated", [({"source": "stream", "annotate": {}}, True),
                                                 ({"source": "stream"}, False), ({}, True)],
                         ids=["drawn", "a-native-recorders-segments", "rebuilt-from-segments"])
@pytest.mark.asyncio
async def test_a_recordings_entry_says_whether_its_video_was_drawn_on_as_its_drivers_own_manifest_says(
        store, manifest, annotated):
    """A driver that annotates can still hand over finished segments, which aren't drawn on and whose manifest names
    no annotate; a manifest rebuilt from the segments alone can't say, so the start's answer stands."""
    computer = _Computer(store)
    computer.environment_card, computer.manifest = _ANNOTATING, manifest
    context = await _end().execute(await _start().execute(_context(computer)))

    assert context.metadata[RECORDINGS_KEY]["desk"]["annotated"] is annotated


#: A long run's segments: registering 120 on the loop held every other step of a run for 11 s.
_LONG = 120


def _held_writes(monkeypatch) -> LoopTurns:
    documents, turns = get_artifact_store(), LoopTurns()
    monkeypatch.setattr(documents, "put_document", turns.hold(documents.put_document))
    return turns


def _ends_long(store, computer: _Computer) -> None:
    """Have ``computer``'s recording end with ``_LONG`` segments, all uploaded; its start and end upload two."""
    segments = [{"index": i, "path": f"rec-1/{i:04d}.mp4", "uploaded": True} for i in range(_LONG)]
    for segment in segments[2:]:
        store.put(f"{computer.root}/{segment['path']}", b"mp4", content_type="video/mp4")
    computer.manifest = {"segments": segments}


@pytest.mark.asyncio
async def test_a_long_recording_is_registered_off_the_event_loop_so_the_runs_other_steps_go_on(store, monkeypatch):
    turns, computer = _held_writes(monkeypatch), _Computer(store)
    context = await _start().execute(_context(computer))
    _ends_long(store, computer)

    entry = (await turns.watch(_end().execute(context))).metadata[RECORDINGS_KEY]["desk"]

    assert (turns.stalled, entry["state"], entry["segments"], entry["missing_segments"]) == (0, "ended", _LONG, 0)
    assert len(Artifact.get(entry["artifact"]["id"]).file_artifact_ids) == _LONG + 1 and turns.writes > _LONG


@pytest.mark.asyncio
async def test_an_end_cancelled_while_it_registers_finishes_registering_first_so_teardown_wont_register_it_again(
        store, monkeypatch):
    turns, computer = _held_writes(monkeypatch), _Computer(store)
    context = await _start().execute(_context(computer))
    _ends_long(store, computer)

    ending = asyncio.ensure_future(_end().execute(context))
    turning = asyncio.ensure_future(turns.turning(ending))
    assert await asyncio.to_thread(turns.writing.wait, 5)
    ending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ending
    await turning
    entry = context.metadata[RECORDINGS_KEY]["desk"]

    assert (turns.stalled, entry["state"], entry["segments"]) == (0, "ended", _LONG)
    assert len(Artifact.get(entry["artifact"]["id"]).file_artifact_ids) == _LONG + 1
