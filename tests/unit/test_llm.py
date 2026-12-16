"""LLM layer tests. No real model is called.

The Claude CLI is replaced by a stub script that speaks the same JSON. The openai_compat path
runs against a fake local HTTP server, not a real Groq or OpenAI endpoint.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Literal

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field

from src.config import Settings
from src.llm import claude_cli, openai_compat
from src.llm.claude_cli import ClaudeCLIChat
from src.llm.client import CachedLLM, LLMError, LLMUnavailable, build_llm, extract_json
from src.llm.openai_compat import make_openai_chat, openai_chat_factory, strictify


class Answer(BaseModel):
    value: int


class Script:
    """Hands out scripted replies and records every prompt it was sent."""

    def __init__(self, *replies: str, cost: float | None = 0.01):
        self.replies = list(replies)
        self.cost = cost
        self.seen: list[list[Any]] = []
        self.lock = threading.Lock()

    def __call__(self, messages):
        with self.lock:
            self.seen.append(list(messages))
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class FakeChat(BaseChatModel):
    script: Any

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = self.script(messages)
        msg = AIMessage(
            content=text,
            response_metadata={"cost_usd": self.script.cost, "resolved_model": "fake-resolved"},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def settings_for(tmp_path, mode="auto", **kw) -> Settings:
    return dataclasses.replace(Settings(), cache_dir=tmp_path / "cache", llm_mode=mode, **kw)


def make(tmp_path, script: Script, mode="auto") -> CachedLLM:
    return CachedLLM(settings_for(tmp_path, mode), lambda model, schema: FakeChat(script=script))


def ask(llm, user="q", sample=0, model="m", schema=Answer):
    return llm.structured(model=model, system="sys", user=user, schema=schema, sample=sample)


def test_second_identical_request_is_served_from_cache(tmp_path):
    script = Script('{"value": 7}')
    llm = make(tmp_path, script)
    assert ask(llm).value == 7
    assert ask(llm).value == 7
    assert len(script.seen) == 1
    assert llm.live_calls == 1


def test_sample_model_and_prompt_each_change_the_cache_key(tmp_path):
    script = Script('{"value": 1}')
    llm = make(tmp_path, script)
    ask(llm, sample=0)
    ask(llm, sample=1)
    ask(llm, model="other")
    ask(llm, user="different")
    assert len(script.seen) == 4
    assert len(list((tmp_path / "cache").glob("*.json"))) == 4


def test_cache_entry_has_no_timestamp_or_local_path(tmp_path):
    llm = make(tmp_path, Script('{"value": 3}'))
    ask(llm)
    (path,) = (tmp_path / "cache").glob("*.json")
    text = path.read_text(encoding="utf-8")
    entry = json.loads(text)
    assert set(entry) == {
        "version", "schema", "schema_sha256", "sample", "requested_model", "resolved_model",
        "cost_usd", "duration_seconds", "prompt_tokens", "completion_tokens", "output",
    }  # fmt: skip
    assert entry["output"] == {"value": 3}
    assert entry["requested_model"] == "m" and entry["resolved_model"] == "fake-resolved"
    assert entry["cost_usd"] == 0.01
    assert str(tmp_path) not in text
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_replay_mode_miss_is_llm_unavailable_and_makes_no_call(tmp_path):
    script = Script('{"value": 1}')
    llm = make(tmp_path, script, mode="replay")
    with pytest.raises(LLMUnavailable, match="Replay mode"):
        ask(llm)
    assert script.seen == []


def test_replay_mode_hit_after_recording(tmp_path):
    ask(make(tmp_path, Script('{"value": 9}')))
    script = Script("never used")
    replayed = ask(make(tmp_path, script, mode="replay"))
    assert replayed.value == 9
    assert script.seen == []


def test_llm_unavailable_is_not_an_llm_error():
    assert not issubclass(LLMUnavailable, LLMError)
    assert not issubclass(LLMError, LLMUnavailable)


def test_stale_schema_entry_is_a_miss(tmp_path):
    script = Script('{"value": 5}')
    llm = make(tmp_path, script)
    ask(llm)
    (path,) = (tmp_path / "cache").glob("*.json")
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["schema_sha256"] = "stale"
    path.write_text(json.dumps(entry), encoding="utf-8")
    ask(llm)
    assert len(script.seen) == 2


def test_cached_output_that_no_longer_validates_is_a_miss(tmp_path):
    script = Script('{"value": 5}')
    llm = make(tmp_path, script)
    ask(llm)
    (path,) = (tmp_path / "cache").glob("*.json")
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["output"] = {"value": "not a number"}
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert ask(llm).value == 5
    assert len(script.seen) == 2


def test_invalid_reply_is_re_asked_with_the_error_text(tmp_path):
    script = Script("not json at all", '{"value": "x"}', '```json\n{"value": 4}\n```')
    llm = make(tmp_path, script)
    assert ask(llm).value == 4
    assert len(script.seen) == 3
    second_prompt = script.seen[1][-1].content
    assert "rejected" in second_prompt and "not json at all" in second_prompt
    third_prompt = script.seen[2][-1].content
    assert "Input should be a valid integer" in third_prompt


def test_gives_up_after_two_re_asks(tmp_path):
    script = Script("nope")
    llm = make(tmp_path, script)
    with pytest.raises(LLMError, match="2 re-asks"):
        ask(llm)
    assert len(script.seen) == 3
    assert not list((tmp_path / "cache").glob("*.json"))


def test_schema_is_in_the_prompt_and_system_is_a_system_message(tmp_path):
    script = Script('{"value": 1}')
    ask(make(tmp_path, script))
    system, human = script.seen[0]
    assert isinstance(system, SystemMessage) and system.content == "sys"
    assert isinstance(human, HumanMessage)
    assert (
        human.content.startswith("q")
        and '"value"' in human.content
        and "JSON schema" in human.content
    )


def test_backend_exceptions_become_llm_error(tmp_path):
    class Boom(Script):
        def __call__(self, messages):
            raise ConnectionError("down")

    with pytest.raises(LLMError, match="down"):
        ask(make(tmp_path, Boom()))


def test_parallel_calls_with_different_samples_all_land_in_the_cache(tmp_path):
    script = Script('{"value": 1}')
    llm = make(tmp_path, script)
    threads = [threading.Thread(target=ask, args=(llm,), kwargs={"sample": i}) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert llm.live_calls == 12
    files = list((tmp_path / "cache").glob("*.json"))
    assert len(files) == 12
    assert all(json.loads(f.read_text(encoding="utf-8"))["output"] == {"value": 1} for f in files)
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_parallel_identical_requests_call_the_model_once(tmp_path):
    script = Script('{"value": 2}')
    llm = make(tmp_path, script)
    results = []
    threads = [threading.Thread(target=lambda: results.append(ask(llm).value)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == [2] * 8
    assert len(script.seen) == 1


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Here you go: {"a": 1} Hope it helps.', {"a": 1}),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


# ---- Claude CLI, through a stub that stands in for the `claude` executable ----

STUB = textwrap.dedent(
    """
    import json, os, sys, time
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    text = sys.stdin.read()
    if "SLEEP" in text:
        time.sleep(60)
    if "LOGIN" in text:
        print(json.dumps({"is_error": True, "result": "Not logged in · Please run /login"}))
        sys.exit(1)
    if "RATELIMIT" in text:
        print(json.dumps({"is_error": True, "result": "Claude usage limit reached"}))
        sys.exit(1)
    out = {
        "is_error": False,
        "total_cost_usd": 0.0123,
        "modelUsage": {"claude-small": {"costUSD": 0.001}, "claude-test-1": {"costUSD": 0.0113}},
        "structured_output": {"echo": text, "argv": sys.argv[1:], "cwd_entries": os.listdir(".")},
    }
    print(json.dumps(out, ensure_ascii=False))
    """
)


@pytest.fixture
def stub_claude(tmp_path, monkeypatch):
    script = tmp_path / "stub_claude.py"
    script.write_text(STUB, encoding="utf-8")
    monkeypatch.setattr(claude_cli, "_base_command", lambda: [sys.executable, str(script)])
    monkeypatch.setattr(claude_cli, "RATE_LIMIT_BACKOFF_SECONDS", (0.0, 0.0))


def test_cli_flags_utf8_and_empty_working_directory(stub_claude):
    chat = ClaudeCLIChat(model="opus", json_schema={"type": "object"}, timeout_seconds=60)
    reply = chat.invoke([SystemMessage("be brief"), HumanMessage("Price is ₹1,200 and 5 < 6")])
    out = json.loads(reply.content)
    assert out["echo"] == "Price is ₹1,200 and 5 < 6"
    assert out["cwd_entries"] == []
    argv = out["argv"]
    assert argv[:2] == ["-p", "--model"] and argv[2] == "opus"
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--json-schema"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--system-prompt") + 1] == "be brief"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert json.loads(argv[argv.index("--json-schema") + 1]) == {"type": "object"}
    assert reply.response_metadata["cost_usd"] == 0.0123
    assert reply.response_metadata["resolved_model"] == "claude-test-1"


def test_cli_long_system_prompt_moves_to_stdin(stub_claude):
    long_system = "RULES " * 6000
    reply = ClaudeCLIChat(model="m").invoke([SystemMessage(long_system), HumanMessage("hi")])
    # no json_schema was bound, so the stub's structured_output is ignored and result is empty
    assert reply.content == ""
    chat = ClaudeCLIChat(model="m", json_schema={"type": "object"})
    out = json.loads(chat.invoke([SystemMessage(long_system), HumanMessage("hi")]).content)
    assert out["echo"].startswith("RULES RULES") and out["echo"].endswith("hi")
    assert max(len(a) for a in out["argv"]) < claude_cli.MAX_ARG_CHARS


def test_cli_through_the_client_caches_cost_and_resolved_model(stub_claude, tmp_path):
    class Echo(BaseModel):
        echo: str
        argv: list[str]
        cwd_entries: list[str]

    llm = CachedLLM(
        settings_for(tmp_path),
        lambda model, schema: ClaudeCLIChat(model=model, json_schema=schema),
    )
    first = ask(llm, user="₹ amount", schema=Echo)
    assert "₹ amount" in first.echo
    (path,) = (tmp_path / "cache").glob("*.json")
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert entry["cost_usd"] == 0.0123 and entry["resolved_model"] == "claude-test-1"
    assert ask(llm, user="₹ amount", schema=Echo) == first
    assert llm.live_calls == 1


def test_cli_timeout_is_llm_error(stub_claude):
    chat = ClaudeCLIChat(model="m", timeout_seconds=1)
    with pytest.raises(LLMError, match="timed out"):
        chat.invoke([HumanMessage("SLEEP")])


def test_cli_login_failure_is_llm_unavailable(stub_claude):
    with pytest.raises(LLMUnavailable, match="login"):
        ClaudeCLIChat(model="m").invoke([HumanMessage("LOGIN")])


def test_cli_rate_limit_that_persists_is_llm_unavailable(stub_claude):
    with pytest.raises(LLMUnavailable, match="limit"):
        ClaudeCLIChat(model="m").invoke([HumanMessage("RATELIMIT")])


def test_missing_claude_executable_is_llm_unavailable(monkeypatch):
    monkeypatch.setattr(claude_cli.shutil, "which", lambda name: None)
    with pytest.raises(LLMUnavailable, match="not on PATH"):
        ClaudeCLIChat(model="m").invoke([HumanMessage("hi")])


def test_batch_shim_is_refused(monkeypatch):
    monkeypatch.setattr(claude_cli.shutil, "which", lambda name: r"C:\npm\claude.cmd")
    with pytest.raises(LLMUnavailable, match="batch shim"):
        ClaudeCLIChat(model="m").invoke([HumanMessage("hi")])


def test_build_llm_rejects_unknown_backend():
    with pytest.raises(LLMUnavailable):
        build_llm(dataclasses.replace(Settings(), llm_backend="nope"))


# ---- openai_compat against a fake local server (no real Groq call) ----


class FakeServer:
    """Speaks the chat-completions format. `queue` holds (status, headers, error_message) to send
    before the first normal 200 reply."""

    def __init__(self):
        self.seen: list[dict[str, Any]] = []
        self.queue: list[tuple[int, dict[str, str], str]] = []
        self.finish_reason = "stop"
        self.content = '{"value": 11}'
        self.url = ""


@pytest.fixture
def fake_openai_server():
    fake = FakeServer()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.seen.append(
                {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
            )
            headers: dict[str, str] = {}
            if fake.queue:
                status, headers, message = fake.queue.pop(0)
                payload = {"error": {"message": message, "type": "x", "code": "x"}}
            else:
                status = 200
                payload = {
                    "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": fake.finish_reason,
                                 "message": {"role": "assistant", "content": fake.content}}],
                    "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
                }  # fmt: skip
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    fake.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield fake
    server.shutdown()


def groq_llm(tmp_path, fake, key="test-key", mode="auto") -> CachedLLM:
    settings = settings_for(tmp_path, mode, llm_backend="openai_compat",
                            openai_base_url=fake.url, openai_api_key=key)  # fmt: skip
    return build_llm(settings)


def test_openai_compat_round_trip_with_strict_schema_and_token_usage(fake_openai_server, tmp_path):
    fake = fake_openai_server
    llm = groq_llm(tmp_path, fake)
    assert ask(llm, model="openai/gpt-oss-120b").value == 11
    assert ask(llm, model="openai/gpt-oss-120b").value == 11
    assert len(fake.seen) == 1
    request = fake.seen[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer test-key"
    body = request["body"]
    assert body["model"] == "openai/gpt-oss-120b"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["required"] == ["value"]
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert body["include_reasoning"] is False
    assert body["max_completion_tokens"] == 4096
    (path,) = (tmp_path / "cache").glob("*.json")
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert entry["prompt_tokens"] == 123 and entry["completion_tokens"] == 45
    assert entry["resolved_model"] == "openai/gpt-oss-120b"
    assert (llm.prompt_tokens, llm.completion_tokens) == (123, 45)


def test_qwen_gets_reasoning_format_hidden(fake_openai_server, tmp_path):
    fake = fake_openai_server
    ask(groq_llm(tmp_path, fake), model="qwen/qwen3.8-27b")
    body = fake.seen[0]["body"]
    assert body["reasoning_format"] == "hidden"
    assert "include_reasoning" not in body


def test_429_waits_for_retry_after_then_succeeds(fake_openai_server, tmp_path, monkeypatch):
    fake = fake_openai_server
    fake.queue = [(429, {"retry-after": "7"}, "Rate limit reached ... on tokens per minute (TPM)")]
    sleeps: list[float] = []
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)
    assert ask(groq_llm(tmp_path, fake), model="m").value == 11
    assert len(fake.seen) == 2
    assert 7 <= sleeps[0] <= 8


def test_429_retry_after_is_read_from_the_message_when_the_header_is_missing(
    fake_openai_server, tmp_path, monkeypatch
):
    fake = fake_openai_server
    fake.queue = [
        (429, {}, "Rate limit reached on tokens per minute (TPM): try again in 3.5s. Visit")
    ]
    sleeps: list[float] = []
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)
    ask(groq_llm(tmp_path, fake), model="m")
    assert 3.5 <= sleeps[0] <= 4.5


def test_daily_limit_is_llm_unavailable_with_reset_time(fake_openai_server, tmp_path, monkeypatch):
    fake = fake_openai_server
    fake.queue = [
        (429, {"retry-after": "860"}, "Rate limit reached on requests per day (RPD): Limit 100")
    ]
    monkeypatch.setattr(openai_compat.time, "sleep", lambda s: pytest.fail("must not wait"))
    with pytest.raises(LLMUnavailable, match=r"daily.*UTC"):
        ask(groq_llm(tmp_path, fake), model="m")
    assert len(fake.seen) == 1


def test_a_minute_limit_that_never_clears_gives_up_after_the_wait_budget(
    fake_openai_server, tmp_path, monkeypatch
):
    fake = fake_openai_server
    fake.queue = [(429, {"retry-after": "60"}, "tokens per minute (TPM)")] * 20
    monkeypatch.setattr(openai_compat.time, "sleep", lambda s: None)
    with pytest.raises(LLMUnavailable, match="still limited"):
        ask(groq_llm(tmp_path, fake), model="m")
    assert len(fake.seen) == 5  # four waits of ~60s fit in the 300s budget, the fifth would not


def test_openai_client_does_not_retry_by_itself(fake_openai_server, tmp_path):
    fake = fake_openai_server
    fake.queue = [(500, {}, "server broke")]
    with pytest.raises(LLMError):
        ask(groq_llm(tmp_path, fake), model="m")
    assert len(fake.seen) == 1


def test_413_is_reported_as_too_large(fake_openai_server, tmp_path):
    fake = fake_openai_server
    fake.queue = [
        (413, {}, "Request too large ... tokens per minute (TPM): Limit 8000, Requested 10500")
    ]
    with pytest.raises(LLMError, match="Request too large.*8K"):
        ask(groq_llm(tmp_path, fake), model="m")


def test_slightly_too_large_request_is_sent_again_with_a_smaller_limit(
    fake_openai_server, tmp_path
):
    fake = fake_openai_server
    fake.queue = [(413, {}, "Request too large ... (TPM): Limit 8000, Requested 8084, please")]
    ask(groq_llm(tmp_path, fake), model="m")
    limits = [r["body"]["max_completion_tokens"] for r in fake.seen]
    assert limits == [4096, 4096 - 84 - 50]


def test_invalid_json_from_strict_mode_is_retried_once(fake_openai_server, tmp_path):
    fake = fake_openai_server
    bad = (400, {}, "Failed to validate JSON. Please adjust your prompt.")
    fake.queue = [bad]
    ask(groq_llm(tmp_path, fake), model="m")
    assert len(fake.seen) == 2
    fake.queue = [bad, bad]
    with pytest.raises(LLMError, match="Failed to validate JSON"):
        ask(groq_llm(tmp_path, fake), user="another", model="m")
    assert len(fake.seen) == 4


def test_truncated_output_is_reported(fake_openai_server, tmp_path):
    fake = fake_openai_server
    fake.finish_reason = "length"
    with pytest.raises(LLMError, match="cut off"):
        ask(groq_llm(tmp_path, fake), model="m")


def test_auth_failure_is_llm_unavailable(fake_openai_server, tmp_path):
    fake = fake_openai_server
    fake.queue = [(401, {}, "Invalid API Key")]
    with pytest.raises(LLMUnavailable):
        ask(groq_llm(tmp_path, fake), model="m")


def test_missing_api_key_is_llm_unavailable(tmp_path):
    settings = settings_for(tmp_path, openai_api_key="")
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        make_openai_chat(settings, "m")
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        ask(CachedLLM(settings, openai_chat_factory(settings)))


class Nested(BaseModel):
    note: str = Field(min_length=1, max_length=50)
    rank: int = Field(ge=1, le=4, default=2)
    pick: Literal["A", "B"]
    only: Literal["QUANT"] = "QUANT"
    tags: list[str] = Field(default=[], min_length=0)
    maybe: str | None = None


class Outer(BaseModel):
    inner: Nested
    items: list[Nested] = Field(min_length=1)


def test_strictify_makes_every_property_required_and_drops_unsupported_keywords():
    schema = strictify(Outer.model_json_schema())
    text = json.dumps(schema)
    for banned in (
        "default",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "minItems",
        "title",
        "const",
    ):
        assert f'"{banned}"' not in text, banned
    nested = schema["$defs"]["Nested"]
    assert nested["required"] == list(nested["properties"])
    assert nested["additionalProperties"] is False
    assert schema["required"] == ["inner", "items"] and schema["additionalProperties"] is False
    assert nested["properties"]["only"] == {"enum": ["QUANT"], "type": "string"}
    assert nested["properties"]["maybe"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert schema["properties"]["inner"] == {"$ref": "#/$defs/Nested"}


def test_strictify_covers_the_real_pipeline_schemas():
    from src.schemas import BlindSolve, QuestionDraft
    from src.validator.programmatic import SolverProgram

    for model in (QuestionDraft, BlindSolve, SolverProgram):
        text = json.dumps(strictify(model.model_json_schema()))
        assert '"default"' not in text and '"minLength"' not in text and '"const"' not in text
