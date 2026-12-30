"""A stored run's atif/1 copies exported in Harbor's trial layout: a folder per agent and A2A context, its documents
chained as Harbor's SFT exporter follows them, the media they name beside them, secrets redacted, opaque reasoning left
out unless asked for, and every document written checked as a reader checks someone else's."""
from __future__ import annotations

import copy
import functools
import json
from pathlib import Path
from typing import Any

import pytest
from agentenv_protocol.atif import errors_in, media_refs, validate

import agent_env.trajectory.export as export_module
from agent_env.config import configure
from agent_env.task_step.context import AtifCopiesMetadata
from agent_env.task_step.snapshot_utils.atif_copies import document_name, is_document_name
from agent_env.trajectory import CONTINUATION, RUN_SECRET, TRACES, TRAJECTORY, export_copies, export_traces
from tst.util.atif_recorded import Replayed, replayed
from tst.util.granting_object_store import GrantingObjectStore

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "packages/agentenv-protocol/src/agentenv_protocol/atif/fixtures"
PROTOCOL_FIXTURES = sorted(path.stem for path in FIXTURES.glob("*.json"))
CLAUDE_CODE_SCENARIOS = sorted(path.stem for path in (REPO / "tst/data/claude_code_atif").glob("*.json")
                               if not path.name.endswith(".expected.json"))


@functools.cache
def _claude_code() -> dict[str, Replayed]:
    """Claude Code's recorded runs replayed with their media, once per process and only when a test reads them."""
    return {run.scenario: run for run in replayed("claude-code")}


@pytest.fixture
def store(tmp_path) -> GrantingObjectStore:
    store = GrantingObjectStore(str(tmp_path / "store"))
    configure(object_store=store)
    return store


def _stored(store: GrantingObjectStore, agents: dict[str, list[dict[str, Any]]],
            media: dict[str, bytes] | None = None) -> AtifCopiesMetadata:
    """Each agent's documents stored as a run stores them, ``<trajectory_id>.json`` in its folder, with ``media``."""
    copies = AtifCopiesMetadata(run="run-1", agents={})
    for agent, documents in agents.items():
        folder = f"artifacts/atif/instance_id=run-1/{agent}/"
        for document in documents:
            store.put(f"{folder}{document['trajectory_id']}.json", json.dumps(document).encode(), allow_overwrite=True)
        for path, data in (media or {}).items():
            store.put(f"{folder}{path}", data, allow_overwrite=True)
        store.put(f"{folder}turns/t1/aux.json", b"[]", allow_overwrite=True)
        copies["agents"][agent] = {"folder": store.object_url(folder), "sessions": {}}
    return copies


def _document(name: str, *, trajectory_id: str | None = None, session_id: str | None = None) -> dict[str, Any]:
    document = json.loads((FIXTURES / f"{name}.json").read_text())
    document["trajectory_id"] = trajectory_id or name
    if session_id is not None:
        document["session_id"] = session_id
    return document


def _fixture_media() -> dict[str, bytes]:
    return {f"media/{path.name}": path.read_bytes() for path in (FIXTURES / "media").iterdir() if path.is_file()}


def _harbor_chain(agent_folder: Path) -> list[dict[str, Any]]:
    """The documents in the order Harbor's SFT exporter reads them: ``trajectory.json``, then each
    ``continued_trajectory_ref`` resolved against the ``agent/`` folder until one is missing."""
    chain, path = [], agent_folder / TRAJECTORY
    while path.is_file():
        chain.append(json.loads(path.read_text()))
        ref = chain[-1].get("continued_trajectory_ref")
        path = agent_folder / ref if ref else agent_folder / "-"
    return chain


@pytest.mark.parametrize("name", PROTOCOL_FIXTURES)
def test_each_protocol_fixture_exports_and_checks(store, tmp_path, name):
    copies = _stored(store, {"solver": [_document(name)]}, _fixture_media())
    result = export_copies(copies, tmp_path / "out")
    [trial] = result.trials
    assert trial.errors == []
    agent_folder = trial.folder / "agent"
    [written] = _harbor_chain(agent_folder)
    assert errors_in(validate(written, reader=True, media=agent_folder)) == []
    assert sorted(trial.media) == sorted({ref.path for ref in media_refs(written)})
    assert all((agent_folder / path).is_file() for path in trial.media)


@pytest.mark.parametrize("scenario", CLAUDE_CODE_SCENARIOS)
def test_each_claude_code_recording_exports_and_checks(store, tmp_path, scenario):
    run = _claude_code()[scenario]
    document = {**run.document, "trajectory_id": f"cc-{scenario}"}
    copies = _stored(store, {"claude-code": [document]}, run.media)
    [trial] = export_copies(copies, tmp_path / "out").trials
    assert trial.errors == []
    assert sorted(trial.media) == sorted(run.media)
    [written] = _harbor_chain(trial.folder / "agent")
    assert len(written["steps"]) == len(document["steps"])


def test_a_restarted_context_exports_as_a_chain_harbor_follows_in_order(store, tmp_path):
    first = _document("coding", trajectory_id="first", session_id="ctx-1")
    second = _document("two_turns", trajectory_id="second", session_id="ctx-1")
    third = _document("late_result", trajectory_id="third", session_id="ctx-1")
    first["continued_trajectory_ref"], second["continued_trajectory_ref"] = "second.json", "third.json"
    [trial] = export_copies(_stored(store, {"solver": [third, first, second]}), tmp_path / "out").trials
    assert trial.documents == [TRAJECTORY, CONTINUATION.format(n=1), CONTINUATION.format(n=2)]
    assert trial.errors == []
    chain = _harbor_chain(trial.folder / "agent")
    assert [document["trajectory_id"] for document in chain] == ["first", "second", "third"]
    assert [document.get("continued_trajectory_ref") for document in chain] == [
        "trajectory.cont-1.json", "trajectory.cont-2.json", None]


def test_documents_of_one_context_the_worker_did_not_link_are_joined_by_their_first_steps_times(store, tmp_path):
    later = _document("two_turns", trajectory_id="a-later", session_id="ctx-1")
    earlier = _document("coding", trajectory_id="z-earlier", session_id="ctx-1")
    earlier["steps"][0]["timestamp"], later["steps"][0]["timestamp"] = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"
    [trial] = export_copies(_stored(store, {"solver": [later, earlier]}), tmp_path / "out").trials
    assert [document["trajectory_id"] for document in _harbor_chain(trial.folder / "agent")] == ["z-earlier", "a-later"]


def test_each_agent_and_context_gets_a_trial_folder_of_its_own(store, tmp_path):
    copies = _stored(store, {
        "solver": [_document("coding", trajectory_id="s1", session_id="ctx-1"),
                   _document("two_turns", trajectory_id="s2", session_id="ctx-2")],
        "user/sim": [_document("late_result", trajectory_id="u1", session_id="ctx-1")],
    })
    result = export_copies(copies, tmp_path / "out")
    assert sorted(trial.folder.name for trial in result.trials) == ["solver__ctx-1", "solver__ctx-2", "user_sim__ctx-1"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["solver__ctx-1", "solver__ctx-2",
                                                                          "user_sim__ctx-1"]
    assert not list((tmp_path / "out").rglob("aux.json"))


def _reasoning_blocks(document: dict[str, Any]) -> list[dict[str, Any]]:
    found = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            blocks = ((value.get("extra") or {}).get("agentenv") or {}).get("reasoning")
            found.extend(blocks if isinstance(blocks, list) else [])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(document)
    return found


def test_opaque_reasoning_is_left_out_unless_asked_for(store, tmp_path):
    document = _document("coding")
    blocks = _reasoning_blocks(document)
    assert blocks and any("signature" in block for block in blocks)
    blocks[0]["data"] = "ciphertext-of-a-redacted-block"
    copies = _stored(store, {"solver": [document]})
    [left_out] = export_copies(copies, tmp_path / "out").trials
    written = json.loads((left_out.folder / "agent" / TRAJECTORY).read_text())
    assert _reasoning_blocks(written) and all(
        "signature" not in block and "data" not in block for block in _reasoning_blocks(written))
    assert all("chars" in block for block in _reasoning_blocks(written))
    [kept] = export_copies(copies, tmp_path / "kept", reasoning=True).trials
    assert _reasoning_blocks(json.loads((kept.folder / "agent" / TRAJECTORY).read_text())) == _reasoning_blocks(document)


def test_secrets_in_a_tool_result_are_redacted(store, tmp_path):
    document = _document("coding")
    step = next(step for step in document["steps"] if (step.get("observation") or {}).get("results"))
    result = step["observation"]["results"][0]
    planted = ("aws AKIAABCDEFGHIJKLMNOP and anthropic sk-ant-api03-abcdefghijklmnopqrstuvwxyz and the run's own "
               "key run-secret-value-123 and, JSON-escaped, \"pw\\\"run-secret-value-123\"")
    result["content"] = planted
    copies = _stored(store, {"solver": [document]})
    [trial] = export_copies(copies, tmp_path / "out", known_secrets=["run-secret-value-123"]).trials
    text = (trial.folder / "agent" / TRAJECTORY).read_text()
    for secret in ("AKIAABCDEFGHIJKLMNOP", "sk-ant-api03", "run-secret-value-123"):
        assert secret not in text
    assert trial.redacted == {"aws-access-key-id": 1, "anthropic-key": 1, RUN_SECRET: 2}
    assert "[redacted:20]" in text
    assert trial.errors == []


def test_a_media_file_the_store_lacks_or_holds_other_bytes_for_is_reported_not_copied(store, tmp_path):
    media = _fixture_media()
    document = _document("computer_use")
    [first, second, *_] = sorted({ref.path for ref in media_refs(document)})
    del media[first]
    media[second] = b"not the bytes its name says"
    [trial] = export_copies(_stored(store, {"solver": [document]}, media), tmp_path / "out").trials
    assert first not in trial.media and second not in trial.media
    assert not (trial.folder / "agent" / first).exists() and not (trial.folder / "agent" / second).exists()
    assert {finding.rule for finding in trial.errors} == {"media-bytes"}
    reported = " ".join(map(str, trial.errors))
    assert first in reported and second in reported


def test_an_export_refuses_a_folder_that_already_holds_files(store, tmp_path):
    copies = _stored(store, {"solver": [_document("coding")]})
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "left.txt").write_text("x")
    with pytest.raises(ValueError, match="already holds files"):
        export_copies(copies, tmp_path / "out")


def test_the_stored_documents_are_left_as_they_were(store, tmp_path):
    document = _document("coding", session_id="ctx-1")
    stored = copy.deepcopy(document)
    copies = _stored(store, {"solver": [document]})
    export_copies(copies, tmp_path / "out", known_secrets=["nothing-like-it"])
    assert json.loads(store.read("artifacts/atif/instance_id=run-1/solver/coding.json")) == stored


def test_documents_in_a_loop_of_links_are_still_exported(store, tmp_path):
    first = _document("coding", trajectory_id="first", session_id="ctx-1")
    second = _document("two_turns", trajectory_id="second", session_id="ctx-1")
    first["continued_trajectory_ref"], second["continued_trajectory_ref"] = "second.json", "first.json"
    first["steps"][0]["timestamp"], second["steps"][0]["timestamp"] = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"
    [trial] = export_copies(_stored(store, {"solver": [first, second]}), tmp_path / "out").trials
    assert [document["trajectory_id"] for document in _harbor_chain(trial.folder / "agent")] == ["first", "second"]


def test_an_export_stopped_partway_leaves_no_folder(store, tmp_path, monkeypatch):
    copies = _stored(store, {"solver": [_document("computer_use")]}, _fixture_media())
    reads = []

    def read(key: str) -> bytes:
        reads.append(key)
        if "/media/" in key and len([read for read in reads if "/media/" in read]) == 2:
            raise OSError("the store went away")
        return type(store).read(store, key)

    monkeypatch.setattr(store, "read", read)
    with pytest.raises(OSError, match="went away"):
        export_copies(copies, tmp_path / "out")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["store"]


def test_an_empty_folder_given_is_written_into(store, tmp_path):
    (tmp_path / "out").mkdir()
    [trial] = export_copies(_stored(store, {"solver": [_document("coding")]}), tmp_path / "out").trials
    assert (trial.folder / "agent" / TRAJECTORY).is_file() and trial.folder.parent == tmp_path / "out"


def test_a_turn_whose_copy_was_never_stored_is_unexported_unless_a_later_copy_holds_it(store, tmp_path):
    result = export_copies(_stored(store, {"solver": [_document("coding", session_id="ctx-1")]}), tmp_path / "out")
    assert result.trials[0].task_ids == {"task-91c2"}
    held = {"status": "unavailable", "task_id": "task-91c2", "reason": "timeout"}
    lost = {"status": "unavailable", "task_id": "task-91c3", "reason": "timeout"}
    stored = {"status": "valid", "task_id": "task-91c4", "reason": None}
    assert result.unexported([held, lost, stored]) == [lost]


def test_contexts_whose_names_differ_only_in_unsafe_characters_or_case_get_folders_of_their_own(store, tmp_path):
    copies = _stored(store, {"solver": [_document("coding", trajectory_id="a", session_id="ctx/1"),
                                        _document("coding", trajectory_id="b", session_id="ctx_1"),
                                        _document("coding", trajectory_id="c", session_id="CTX_1"),
                                        _document("coding", trajectory_id="d", session_id="..")]})
    result = export_copies(copies, tmp_path / "out")
    names = sorted(trial.folder.name for trial in result.trials)
    assert len({name.lower() for name in names}) == 4 and all(trial.folder.parent == tmp_path / "out"
                                                                 for trial in result.trials)
    assert "solver___" in names


def test_a_suffix_another_context_already_has_is_skipped(store, tmp_path):
    documents = [_document("coding", trajectory_id=name.lower() + str(index), session_id=name)
                 for index, name in enumerate(["ctx", "ctx-3", "CTX", "ctx_3"])]
    for index, document in enumerate(documents):
        document["steps"][0]["timestamp"] = f"2026-01-0{index + 1}T00:00:00Z"
    result = export_copies(_stored(store, {"solver": documents}), tmp_path / "out")
    assert [trial.folder.name for trial in result.trials] == [
        "solver__ctx", "solver__ctx-3", "solver__CTX-2", "solver__ctx_3"]


def test_a_context_whose_loop_of_links_came_first_exports_it_before_a_later_unlinked_document(store, tmp_path):
    first = _document("coding", trajectory_id="z-first", session_id="ctx-1")
    second = _document("two_turns", trajectory_id="y-second", session_id="ctx-1")
    later = _document("late_result", trajectory_id="a-later", session_id="ctx-1")
    first["continued_trajectory_ref"], second["continued_trajectory_ref"] = "y-second.json", "z-first.json"
    for document, day in ((first, 1), (second, 2), (later, 3)):
        document["steps"][0]["timestamp"] = f"2026-01-0{day}T00:00:00Z"
    [trial] = export_copies(_stored(store, {"solver": [later, first, second]}), tmp_path / "out").trials
    assert [document["trajectory_id"] for document in _harbor_chain(trial.folder / "agent")] == [
        "z-first", "y-second", "a-later"]


@pytest.mark.parametrize("steps", [[None], "not steps", 7, [{"step_id": 1, "source": "user", "message": 3}]])
def test_a_copy_shaped_as_no_atif_is_reported_and_the_rest_still_export(store, tmp_path, steps):
    broken = {"schema_version": "ATIF-v1.8", "session_id": "ctx-broken", "trajectory_id": "broken", "steps": steps,
              "agent": {"name": "x", "version": "1"}}
    result = export_copies(_stored(store, {"solver": [broken, _document("computer_use", session_id="ctx-ok")]},
                                   _fixture_media()), tmp_path / "out")
    trials = {trial.session_id: trial for trial in result.trials}
    assert trials["ctx-ok"].errors == [] and trials["ctx-ok"].media
    assert trials["ctx-broken"].errors and trials["ctx-broken"].task_ids == frozenset()


@pytest.mark.parametrize(("name", "document"), [
    ("solver-1.json", True), ("a.b-c_d.json", True), (".hidden.json", False), ("notes.txt", False),
    ("turns/t1/aux.json", False), ("media/" + "0" * 64 + ".png", False), ("t1/live/0-3.jsonl", False),
    ("sub/x.json", False), ("x" * 129 + ".json", False),
])
def test_the_files_an_export_reads_as_documents_are_the_ones_a_run_stores_as_documents(name, document):
    assert is_document_name(name) is document
    if document:
        assert document_name(name.removesuffix(".json")) == name


def _traced(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / TRACES).read_text().splitlines()]


def test_an_otel_export_writes_a_trace_per_agent_and_context_and_nothing_else(store, tmp_path):
    first = _document("coding", trajectory_id="first", session_id="ctx-1")
    second = _document("two_turns", trajectory_id="second", session_id="ctx-1")
    first["continued_trajectory_ref"] = "second.json"
    copies = _stored(store, {"solver": [first, second, _document("computer_use", trajectory_id="c", session_id="ctx-2")],
                             "user": [_document("late_result", session_id="ctx-3")]}, _fixture_media())
    result = export_traces(copies, tmp_path / "out")
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [TRACES]
    traces = _traced(tmp_path / "out")
    assert len(traces) == len(result.trials) == 3
    assert [trial.folder for trial in result.trials] == [tmp_path / "out" / TRACES] * 3
    assert all(trial.errors == [] and trial.media == [] for trial in result.trials)
    spans = [scope["spans"] for traced in traces for resource in traced["resourceSpans"]
             for scope in resource["scopeSpans"]]
    assert [len(found) for found in spans] == [trial.spans for trial in result.trials]
    chained = next(trial for trial in result.trials if trial.session_id == "ctx-1")
    assert chained.documents == [TRAJECTORY, CONTINUATION.format(n=1)]
    assert sum("parentSpanId" not in span for span in spans[result.trials.index(chained)]) == 1


def test_an_otel_export_is_redacted_as_an_atif_export_is(store, tmp_path):
    document = _document("coding")
    result_step = next(step for step in document["steps"] if (step.get("observation") or {}).get("results"))
    result_step["observation"]["results"][0]["content"] = "AKIAABCDEFGHIJKLMNOP and run-secret-value-123"
    [trial] = export_traces(_stored(store, {"solver": [document]}), tmp_path / "out",
                            known_secrets=["run-secret-value-123"]).trials
    text = (tmp_path / "out" / TRACES).read_text()
    assert "AKIAABCDEFGHIJKLMNOP" not in text and "run-secret-value-123" not in text and "[redacted:20]" in text
    assert trial.redacted == {"aws-access-key-id": 1, RUN_SECRET: 1}


def test_an_otel_export_refuses_a_folder_that_holds_files_and_leaves_none_when_stopped(store, tmp_path, monkeypatch):
    copies = _stored(store, {"solver": [_document("coding")]})
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(ValueError, match="already holds files"):
        export_traces(copies, tmp_path / "full")
    monkeypatch.setattr(export_module, "trace", lambda documents, **_: (_ for _ in ()).throw(OSError("stopped")))
    with pytest.raises(OSError, match="stopped"):
        export_traces(copies, tmp_path / "out")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["full", "store"]


@pytest.mark.parametrize("otel", [False, True])
def test_an_export_folder_has_the_permissions_any_folder_its_owner_makes_has(store, tmp_path, otel):
    copies = _stored(store, {"solver": [_document("coding")]})
    (tmp_path / "plain").mkdir()
    (export_traces if otel else export_copies)(copies, tmp_path / "out")
    assert (tmp_path / "out").stat().st_mode & 0o777 == (tmp_path / "plain").stat().st_mode & 0o777


def test_records_sharing_a_context_id_get_ids_of_their_own_and_one_record_the_same_each_time(store, tmp_path):
    copies = _stored(store, {"solver": [_document("coding", trajectory_id="s", session_id="ctx")],
                             "user": [_document("coding", trajectory_id="u", session_id="ctx")]})
    export_traces(copies, tmp_path / "one")
    export_traces(copies, tmp_path / "two")
    one, two = _traced(tmp_path / "one"), _traced(tmp_path / "two")
    assert one == two
    ids = [{span["spanId"] for resource in traced["resourceSpans"] for scope in resource["scopeSpans"]
            for span in scope["spans"]} for traced in one]
    assert not ids[0] & ids[1]
    assert one[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"] != \
        one[1]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
