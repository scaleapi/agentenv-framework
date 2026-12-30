"""Prime Agent's atif/1 recording: its image, INTELLECT-4 through the turn's model relay, each context's agent dir under
/home/agent/contexts (its sessions, and under session-artifacts each subagent's), the pinned CLI's version, and beside
the common scenarios a subagent run through the kernel's ``rlm.spawn`` and its highest reasoning effort, which
INTELLECT-4 gets as ``reasoning_effort: "max"``."""

SPEC = {
    "image": "agentenv-prime-agent",
    "model": "PrimeIntellect/INTELLECT-4",
    "files": "/home/agent/contexts",
    "version": ["prime-agent", "--version"],
    "own": {
        "subagent": {"prompts": [
            "In your Python REPL, use rlm.spawn to start a subagent that runs `wc -l /etc/passwd` and reports the "
            "count back to you, wait for its result, then reply with only that number."]},
        "reasoning": {"config": {"effort": "max"}, "prompts": [
            "Think it through, then reply with only the answer: how many positive integers below 1000 are divisible "
            "by 3 or 5 but not by 15?"]},
    },
}
