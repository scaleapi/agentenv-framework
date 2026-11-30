"""A fake endpoint of each API the OpenCode agent calls a model on (``opencode_bridge.model_api``), for the tests that
run its pinned CLI: Anthropic's Messages API, OpenAI's Responses API and chat completions."""

from tst.util import fake_anthropic, fake_openai, fake_responses

# A model of each API, and a call's counts as that API gives them: 1,000 in, 400 of them read from the cache (and, on
# the Messages API, 50 written to it), and 300 out, 200 of them reasoning.
MODELS = {"messages": "claude-fable-5-2", "responses": "gpt-6.2-astra", "chat": "m"}
USAGE = {
    "messages": {"input_tokens": 550, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 50,
                 "output_tokens": 300},
    "responses": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 300,
                  "output_tokens_details": {"reasoning_tokens": 200}, "total_tokens": 1300},
    "chat": {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300,
             "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens_details": {"reasoning_tokens": 200}},
}


def endpoint(api: str, *, tool: tuple[str, dict] | None = None, usage: dict | None = None, limit: int | None = None):
    """A fake endpoint of ``api`` answering "done", or calling ``tool`` and then answering its result, with ``usage``
    for each call, and ``limit`` as every model's output limit."""
    pages = {"/model_group/info": {"data": [{"max_output_tokens": limit}]}} if limit else {}
    if api == "messages":
        respond = fake_anthropic.tool_then_answer(*tool) if tool else fake_anthropic.answer("done")
        return fake_anthropic.FakeAnthropic("127.0.0.1", respond=respond, pages=pages,
                                            **({"usage": usage} if usage else {}))
    if api == "responses":
        respond = fake_responses.tool_then_answer(*tool) if tool else fake_responses.answer("done")
        return fake_responses.FakeResponses(respond=respond, pages=pages, **({"usage": usage} if usage else {}))
    respond = fake_openai.tool_then_answer(*tool) if tool else fake_openai.answer("done")
    return fake_openai.FakeOpenAI(respond=respond, pages=pages, **({"usage": lambda body: usage} if usage else {}))


def calls(fake) -> list:
    """The model calls ``fake`` took."""
    if isinstance(fake, fake_anthropic.FakeAnthropic):
        return fake.messages()
    return fake.calls() if isinstance(fake, fake_responses.FakeResponses) else fake.completions()
