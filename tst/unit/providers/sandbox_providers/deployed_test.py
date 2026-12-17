"""A run notes each deployment it keeps out of its context as the deployment succeeds; nothing outside a run is
noted."""

import asyncio

from agent_env.providers.sandbox_providers.deployed import Deployed, deployed_on, recording


def test_a_deployment_is_noted_only_inside_a_recording_and_by_the_tasks_it_starts():
    async def judge(name):
        await asyncio.sleep(0)
        deployed_on("agent", name, f"sb-{name}", "local")

    async def main():
        deployed_on("agent", "before", "sb-before", "local")
        with recording() as noted:
            await asyncio.gather(judge("first"), judge("second"))
        deployed_on("agent", "after", "sb-after", "local")
        return list(noted)

    assert asyncio.run(main()) == [Deployed("agent", "first", "sb-first", "local"),
                                   Deployed("agent", "second", "sb-second", "local")]
