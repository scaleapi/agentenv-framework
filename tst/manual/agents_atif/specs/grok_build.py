"""Grok Build's atif/1 recording: its image, Grok 4.6 through the turn's model relay, each context's GROK_HOME under
/home/agent/contexts (its sessions, each with the CLI's chat history), the pinned CLI's version, and beside the common
scenarios a sub-agent run through the CLI's spawn_subagent tool and its highest reasoning effort. The MCP tools of the
browser scenario reach the model through the CLI's search_tool and use_tool."""

SPEC = {
    "image": "agentenv-grok-build",
    "model": "xai/grok-4.6",
    "files": "/home/agent/contexts",
    "version": ["grok", "--version"],
    "own": {
        "subagent": {"prompts": [
            "Use your spawn_subagent tool to start a sub-agent that runs `wc -l /etc/passwd` and reports the count "
            "back to you. Then reply with only that number."]},
        "reasoning": {"config": {"effort": "xhigh"}, "prompts": [
            "Think it through, then reply with only the answer: how many positive integers below 1000 are divisible "
            "by 3 or 5 but not by 15?"]},
    },
}
