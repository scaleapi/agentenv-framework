"""An MCP server that follows its gateway's clock as a declared follower: its clock/v1 sync_time takes the follower's
config, and a background loop long-polls the gateway's watch with it, acknowledging each version it has seen."""
import asyncio
import json
import time

import httpx

from agentenv_protocol import AgentEnvEnvironment, environment_card, extension, tool


@environment_card(name="clockapp")
class ClockAppEnv(AgentEnvEnvironment):
    WATCH_TIMEOUT_S = 60
    WATCH_RETRY_S = 0.5
    FIRST_ANSWER_WAIT_S = 10
    FIRST_ANSWER_POLL_S = 0.1

    def __init__(self) -> None:
        self.shown: dict | None = None
        self.loop: asyncio.Task | None = None
        self.create_app()

    async def _follow(self, watch_url: str, name: str, read_token: str) -> None:
        after = ""
        async with httpx.AsyncClient(timeout=self.WATCH_TIMEOUT_S) as client:
            while True:
                try:
                    answer = await client.get(watch_url, params={"after": after, "follower": name},
                                              headers={"Authorization": f"Bearer {read_token}"})
                    answer.raise_for_status()
                except httpx.HTTPError:
                    await asyncio.sleep(self.WATCH_RETRY_S)
                    continue
                self.shown = answer.json()
                after = self.shown.get("version") or ""

    @extension(uri="urn:agentenv:clock/v1", description="Follow the gateway's clock as a declared follower.")
    async def sync_time(self, env_get_time_url: str, watch_url: str = "", name: str = "", read_token: str = "",
                        timezone: str | None = None) -> dict:
        if self.loop is not None:
            self.loop.cancel()
        self.shown = None
        self.loop = asyncio.create_task(self._follow(watch_url, name, read_token))
        deadline = time.monotonic() + self.FIRST_ANSWER_WAIT_S
        while time.monotonic() < deadline:
            if self.shown is not None:
                return {"synced": True, "version": self.shown.get("version")}
            await asyncio.sleep(self.FIRST_ANSWER_POLL_S)
        raise RuntimeError(f"no answer from {watch_url}")

    @tool(name="{environment_name}_clock")
    def clock(self) -> str:
        """The gateway clock state this server last saw."""
        return json.dumps(self.shown)


if __name__ == "__main__":
    ClockAppEnv().serve()
