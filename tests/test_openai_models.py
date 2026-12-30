"""`openai/<model>`: OpenAI's Responses API first, OpenRouter behind it."""
import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

from agentic_review import llm

LUNA = "openai/gpt-6-luna"
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "d", "parameters": {"type": "object"}}}]
HISTORY = [
    {"role": "system", "content": "review"},
    {"role": "user", "content": "diff"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "body of a"},
]
FLAGGED = (b'{"error":{"message":"Invalid prompt: your prompt was flagged as '
           b'potentially violating our usage policy.","code":"invalid_prompt"}}')


class _Json:
    headers = {"Content-Type": "application/json"}

    def __init__(self, body):
        self._raw = json.dumps(body).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _reply(*output, status="completed", **extra):
    return {"status": status, "output": list(output), "usage": {
        "input_tokens": 100, "output_tokens": 7,
        "input_tokens_details": {"cached_tokens": 60}}, **extra}


def _text(t):
    return {"type": "message", "content": [{"type": "output_text", "text": t}]}


@pytest.fixture
def wire(monkeypatch):
    """`sent` is every (url, payload); `openai` is what OpenAI answers."""
    class Wire:
        sent = []
        openai = _reply(_text("from openai"))

    w = Wire()
    w.sent = []

    def urlopen(req, timeout=None):
        w.sent.append((req.full_url, json.loads(req.data)))
        if "openrouter" in req.full_url:
            return _Json({"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "from openrouter"}}]})
        if isinstance(w.openai, Exception):
            raise w.openai
        return _Json(w.openai)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("OPENAI_API_KEY", "a")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o")
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    llm.reset_usage()
    yield w
    llm.reset_usage()


def _error(code, body):
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(body))


def _turn(**kw):
    return llm.chat_with_tools(HISTORY, TOOLS, model=LUNA,
                               reasoning_effort="medium", **kw)


def test_a_turn_is_sent_in_the_shape_the_responses_api_takes(wire):
    _turn(max_tokens=1000, sampling={"repetition_penalty": 1.1})
    (url, sent), = wire.sent
    assert url == "https://api.openai.com/v1/responses"
    assert sent == {
        "model": "gpt-6-luna",
        "input": [
            {"role": "system", "content": "review"},
            {"role": "user", "content": "diff"},
            {"type": "function_call", "call_id": "c1", "name": "read_file",
             "arguments": '{"path": "a"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "body of a"},
        ],
        "max_output_tokens": 31_000,
        "store": False,
        "reasoning": {"effort": "medium"},
        "tools": [{"type": "function", "strict": False, "name": "read_file",
                   "description": "d", "parameters": {"type": "object"}}],
        "tool_choice": "auto",
    }


def test_an_answer_schema_and_json_mode_are_both_carried(wire):
    _turn(tool_choice="none", response_format={
        "type": "json_schema", "json_schema": {"name": "review", "schema": {}}})
    llm.chat([{"role": "user", "content": "JSON"}], model=LUNA, json_mode=True)
    assert wire.sent[0][1]["text"] == {"format": {
        "type": "json_schema", "strict": False, "name": "review", "schema": {}}}
    assert wire.sent[0][1]["tool_choice"] == "none"
    assert wire.sent[1][1]["text"] == {"format": {"type": "json_object"}}


def test_a_tool_call_comes_back_as_the_loop_expects_it(wire):
    wire.openai = _reply({"type": "reasoning"}, {
        "type": "function_call", "call_id": "c2", "name": "grep", "arguments": "{}"})
    assert _turn() == {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c2", "type": "function",
         "function": {"name": "grep", "arguments": "{}"}}]}
    assert (llm.USAGE["prompt"], llm.USAGE["cached"], llm.USAGE["completion"]) \
        == (100, 60, 7)


def test_a_cut_off_answer_is_still_a_truncation(wire):
    wire.openai = _reply(_text('{"findings": ['), status="incomplete",
                         incomplete_details={"reason": "max_output_tokens"})
    with pytest.raises(llm.ReviewError, match="truncated"):
        _turn()


@pytest.mark.parametrize("failure", [
    _reply(status="failed", error={"message": "server_error"}),
    _error(429, b'{"error":{"code":"insufficient_quota"}}'),
    _error(400, FLAGGED),
    _reply(status="incomplete", incomplete_details={"reason": "content_filter"}),
    _reply({"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}),
], ids=["failed-with-a-200", "out-of-quota", "prompt-filter", "reply-filter",
        "refusal"])
def test_openrouter_answers_when_openai_will_not(wire, failure):
    wire.openai = failure
    assert _turn(max_tokens=1000)["content"] == "from openrouter"
    url, sent = wire.sent[1]
    assert "openrouter" in url
    assert sent["model"] == LUNA
    assert sent["reasoning"] == {"effort": "medium"}
    assert sent["max_tokens"] == 31_000
    assert "temperature" not in sent


@pytest.mark.parametrize("reply,named", [
    (_reply(status="failed", error={"message": "server_error"}), "server_error"),
    (_reply(status="incomplete", incomplete_details={"reason": "content_filter"}),
     "content_filter"),
    (_reply({"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}),
     "refused: no"),
])
def test_no_answer_is_named_and_still_billed(wire, monkeypatch, reply, named):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    wire.openai = reply
    with pytest.raises(llm.ReviewError, match=named):
        _turn()
    assert llm.USAGE["prompt"] == 100


def test_any_other_400_is_ours_and_is_not_paid_for_twice(wire):
    wire.openai = _error(400, b'{"error":{"message":"Unknown parameter"}}')
    with pytest.raises(llm.ReviewError, match="Unknown parameter"):
        _turn()
    assert len(wire.sent) == 1


def test_the_default_model_has_a_failover_of_the_same_generation():
    """Each provider spells the id its own way and refuses the other's."""
    name = llm.DEFAULT_MODEL.removeprefix("accounts/fireworks/models/")
    assert llm.FAILOVER_MODEL_MAP[llm.DEFAULT_MODEL] == "deepseek/" + name.replace("v4p1", "v4.1")


def test_a_missing_key_names_the_key_this_model_needs(wire, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(llm.ReviewError, match="OPENAI_API_KEY not set"):
        _turn()


@pytest.mark.parametrize("line,expected", [
    ("", "accounts/fireworks/models/deepseek-v4p1-flash-1214 none"),
    ("REVIEW_MODEL=openai/gpt-6-luna\n", "openai/gpt-6-luna medium"),
    ("REVIEW_MODEL=openai/gpt-6-luna\nREVIEW_REASONING_EFFORT=high\n",
     "openai/gpt-6-luna high"),
])
def test_the_env_file_picks_the_model_and_its_reasoning(tmp_path, line, expected):
    """In a subprocess: both are read when the module loads."""
    f = tmp_path / ".env"
    f.write_text(line)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("REVIEW_")}
    out = subprocess.run(
        [sys.executable, "-c", "from agentic_review import llm;"
         "print(llm.DEFAULT_MODEL, llm.DEFAULT_REASONING_EFFORT)"],
        env={**clean, "REVIEW_ENV_FILES": str(f)}, timeout=30,
        capture_output=True, text=True, check=True)
    assert out.stdout.strip() == expected
