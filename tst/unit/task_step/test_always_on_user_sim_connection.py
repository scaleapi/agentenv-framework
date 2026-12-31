"""A user sim ask whose connection fails is sent once more as a new message; failing again, it is the read's user sim
error, and the run ends as one rather than the step raising."""

from __future__ import annotations

import httpx
import pytest

from tst.unit.task_step.always_on_harness import Rig

pytestmark = pytest.mark.usefixtures("local_stores")

DISCONNECTED = "Server disconnected without sending a response."


class _AskingPlugin:
    @staticmethod
    def setup(version, person):
        return {"system_prompt": "you are Linda", "output_format": None}

    @staticmethod
    async def answer(version, person, history, read, ask):
        got = await ask(f"read at {read['time']}")
        return {**(got["structured"] or {"outcome": "no_reply", "message": ""}), "raw": got["text"]}


def _agent(n, texts, rig):
    rig.message("blue or green?") if n == 1 else rig.quiet()
    return ""


@pytest.mark.asyncio
async def test_an_ask_whose_connection_drops_is_sent_again_and_answered(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=_agent, plugin=_AskingPlugin,
              user_texts=[httpx.ReadError(""), '{"outcome": "reply", "message": "blue"}'])
    await rig.arm()

    ctx = await rig.run(rig.step())

    [read, *_] = rig.events(ctx, "user_sim_read")
    assert len(rig.user_calls) == 2
    assert (read["outcome"], read["message"], read["user_sim_error"]) == ("reply", "blue", None)
    assert rig.record(ctx)["end_reason"] != "user_sim_error"


@pytest.mark.asyncio
async def test_an_ask_whose_connection_drops_twice_ends_the_run_as_a_user_sim_error(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=_agent, plugin=_AskingPlugin,
              user_texts=[httpx.RemoteProtocolError(DISCONNECTED), httpx.RemoteProtocolError(DISCONNECTED)])
    await rig.arm()

    ctx = await rig.run(rig.step())

    [read] = rig.events(ctx, "user_sim_read")
    assert len(rig.user_calls) == 2
    assert read["user_sim_error"] == f"user sim connection failed: RemoteProtocolError: {DISCONNECTED}"
    assert rig.record(ctx)["end_reason"] == "user_sim_error"
