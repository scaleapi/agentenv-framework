import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_env.config import Config, configure, get_config, use_config
from agent_env.runner import LocalRunner, get_runner


def test_nested_scopes_restore_the_previous_config_even_on_error():
    default = get_config()
    outer, inner = Config(), Config()
    with use_config(outer) as active:
        assert active is outer
        with pytest.raises(ValueError, match="interrupted"):
            with use_config(inner):
                assert get_config() is inner
                raise ValueError("interrupted")
        assert get_config() is outer
    assert get_config() is default


def test_threads_do_not_share_scopes():
    default = get_config()
    entered = threading.Barrier(2, timeout=5)

    def worker(config):
        with use_config(config):
            entered.wait()
            observed = get_config()
            entered.wait()
        assert get_config() is default
        return observed

    configs = [Config(), Config()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker, configs)) == configs


@pytest.mark.asyncio
async def test_async_tasks_inherit_the_parent_scope_and_isolate_their_own():
    parent = Config()
    entered = asyncio.Barrier(2)

    async def worker(config):
        assert get_config() is parent
        with use_config(config):
            await entered.wait()
            observed = get_config()
            await entered.wait()
        assert get_config() is parent
        return observed

    configs = [Config(), Config()]
    with use_config(parent):
        assert await asyncio.gather(*(worker(config) for config in configs)) == configs
        assert get_config() is parent


def test_configure_installs_the_default_runner_without_replacing_a_scope():
    default, scoped = LocalRunner(), LocalRunner()
    config = Config()
    config.set_runner(scoped)
    with use_config(config):
        configure(runner=default)
        assert get_runner() is scoped
    assert get_runner() is default
