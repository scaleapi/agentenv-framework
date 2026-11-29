"""Muse Code's atif/1 recording: its image, built from its folder since no release publishes it, Muse Spark 1.3 through
the turn's model relay (which also serves the CLI Meta's catalog), each context's config and data homes under
/home/agent/contexts (its sessions, each with the CLI's session log), the pinned CLI's version, and beside the common
scenarios a sub-agent run through the CLI's subagent_spawn tool and its highest reasoning effort."""

SPEC = {
    "image": "agentenv-muse-code",
    "model": "meta_ai/muse-spark-1.3",
    "files": "/home/agent/contexts",
    "version": ["muse", "--version"],
    # Meta's request settings and prompt as the session log keeps them, which the adapter never reads.
    "unshipped": {"session": ("model_request_configured", "context_block_updated")},
    "own": {
        "subagent": {"prompts": [
            "Use your subagent_spawn tool to start a sub-agent that runs `wc -l /etc/passwd` and reports the count "
            "back to you, wait for its result, then reply with only that number."]},
        "reasoning": {"config": {"effort": "max"}, "prompts": [
            "Think it through, then reply with only the answer: how many positive integers below 1000 are divisible "
            "by 3 or 5 but not by 15?"]},
    },
}
