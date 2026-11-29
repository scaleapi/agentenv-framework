"""deploy_sandbox's ports go into the sandbox's publish and firewall commands, so one that isn't a TCP port is a config
problem: running its bundle, task create and validate, and lint refuse the task before it runs."""

import pytest

from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep


def _step(**fields):
    return DeploySandboxTaskStep.from_dict({"id": "s", "type": "deploy_sandbox", "sandbox_name": "box", **fields})


@pytest.mark.parametrize(("fields", "problem"), [
    ({"port": "8080; touch /tmp/pwned"}, "port '8080; touch /tmp/pwned' isn't a port, an integer from 1 to 65535"),
    ({"port": "8080"}, "port '8080' isn't a port, an integer from 1 to 65535"),
    ({"port": 8080.0}, "port 8080.0 isn't a port, an integer from 1 to 65535"),
    ({"port": True}, "port True isn't a port, an integer from 1 to 65535"),
    ({"port": 65536}, "port 65536 isn't a port, an integer from 1 to 65535"),
    ({"sandbox_mode": "vm", "exposed_ports": [8080, "9000 -v /:/host"]},
     "exposed_ports '9000 -v /:/host' isn't a port, an integer from 1 to 65535"),
    ({"sandbox_mode": "vm", "exposed_ports": "8080"}, "exposed_ports is a list of ports, not '8080'"),
])
def test_a_port_that_isnt_a_tcp_port_is_a_config_problem(fields, problem):
    step = _step(**{"sandbox_mode": "container", "image": "img", **fields})

    assert step.config_problems() == [f"deploy_sandbox 's': {problem}"]


def test_tcp_ports_are_no_problem():
    assert _step(sandbox_mode="container", image="img", port=8080).config_problems() == []
    assert _step(sandbox_mode="vm", exposed_ports=[1, 7681, 65535]).config_problems() == []
    assert _step(sandbox_mode="vm").config_problems() == []
