"""Runs the real SDK clients against a local stub server, so no key or network is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from qbank.llm import Verdict, VerdictBatch
from qbank.providers import DEFAULT_MODELS, ProviderError, make_provider

EXPECTED = VerdictBatch(verdicts=[Verdict(number=0, reason="ok", supported=True)])


def claude_body(text, stop="end_turn"):
    return {"id": "m", "type": "message", "role": "assistant", "model": DEFAULT_MODELS["Claude"],
            "content": [{"type": "text", "text": text}], "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def openai_body(text, status="completed"):
    return {"id": "r", "object": "response", "created_at": 0, "status": status, "model": "m",
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "output": [{"type": "message", "id": "o", "role": "assistant", "status": status,
                        "content": [{"type": "output_text", "text": text, "annotations": []}]}]}


def groq_body(text, finish="stop"):
    return {"id": "g", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": text}}]}


BODIES = {"Groq": groq_body, "Claude": claude_body, "OpenAI": openai_body}


@pytest.fixture
def stub(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        reply, seen, once, extra = (200, {}), [], [], {}

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.seen.append((self.path, self.headers, body))
            status, payload = Handler.once.pop(0) if Handler.once else Handler.reply
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for name, value in Handler.extra.items():
                self.send_header(name, value)
            if status == 429:
                self.send_header("Retry-After", "1")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setattr("qbank.providers.GROQ_URL", url + "/openai/v1")
    yield Handler
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("name", ["Groq", "Claude", "OpenAI"])
def test_structured_answer(stub, name):
    stub.reply = (200, BODIES[name](EXPECTED.model_dump_json()))
    assert make_provider(name, "test-key").ask("sys", "prompt", VerdictBatch) == EXPECTED
    path, headers, body = stub.seen[-1]
    assert body["model"] == DEFAULT_MODELS[name]
    if name == "Claude":
        assert path.startswith("/v1/messages") and body["fallbacks"] == "default"
        assert body["output_config"]["format"]["type"] == "json_schema"
    elif name == "Groq":
        assert path == "/openai/v1/chat/completions" and headers["Authorization"] == "Bearer test-key"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 3500
    else:
        assert path == "/v1/responses" and body["store"] is False
        assert body["text"]["format"]["strict"] is True


@pytest.mark.parametrize("name", ["Groq", "Claude", "OpenAI"])
@pytest.mark.parametrize("status,message,fatal", [
    (401, "rejected the API key", True), (404, "no model called", True), (400, "rejected the request", True),
])
def test_errors_are_readable(stub, name, status, message, fatal):
    stub.reply = (status, {"type": "error", "error": {"type": "x", "message": "nope"}})
    with pytest.raises(ProviderError, match=message) as caught:
        make_provider(name, "test-key").ask("sys", "prompt", VerdictBatch)
    assert caught.value.fatal is fatal


@pytest.mark.parametrize("name", ["Groq", "Claude", "OpenAI"])
def test_cut_off_answer(stub, name):
    stub.reply = (200, BODIES[name]('{"verdicts": [{"num', {"Claude": "max_tokens", "OpenAI": "incomplete", "Groq": "length"}[name]))
    with pytest.raises(ProviderError, match="incomplete|no usable"):
        make_provider(name, "test-key").ask("sys", "prompt", VerdictBatch)


def test_groq_waits_out_the_free_plan_limit(stub):
    error = {"error": {"message": "slow down", "code": "rate_limit_exceeded"}}
    stub.once = [(429, error)]
    stub.reply = (200, groq_body(EXPECTED.model_dump_json()))
    assert make_provider("Groq", "test-key").ask("sys", "prompt", VerdictBatch) == EXPECTED


def test_groq_usage_is_read_from_the_reply(stub, monkeypatch):
    usage = {}
    monkeypatch.setattr("qbank.providers.groq_usage", usage)
    stub.reply = (200, groq_body(EXPECTED.model_dump_json()))
    make_provider("Groq", "test-key").ask("sys", "prompt", VerdictBatch)
    assert usage == {}  # no headers, nothing to show
    stub.extra = {"x-ratelimit-remaining-requests": "88", "x-ratelimit-limit-requests": "100",
                  "x-ratelimit-reset-requests": "2h52m48s"}
    make_provider("Groq", "test-key").ask("sys", "prompt", VerdictBatch)
    assert (usage["left"], usage["limit"], usage["full_in"]) == ("88", "100", "2h52m48s")


def test_groq_usage_check_ignores_errors(stub, monkeypatch):
    usage = {}
    monkeypatch.setattr("qbank.providers.groq_usage", usage)
    stub.extra = {"x-ratelimit-remaining-requests": "5", "x-ratelimit-limit-requests": "100",
                  "x-ratelimit-reset-requests": "9m"}
    stub.reply = (500, {"error": {"message": "down"}})
    make_provider("Groq", "test-key").check_usage()
    assert usage["left"] == "5" and len(stub.seen) == 1  # no exception and no retry


def test_groq_request_fits_the_free_plan():
    """Largest request (prompt + schema + reply) must stay under 8,000 tokens (~4 characters each)."""
    from qbank.llm import WRITER_SYSTEM, DraftBatch
    from qbank.providers import GroqProvider

    schema = json.dumps(DraftBatch.model_json_schema())
    avoid = 49 * 100  # a full bank of 50 questions, listed as "do not repeat"
    prompt = len(WRITER_SYSTEM) + len(schema) + GroqProvider.limits.max_section * 1.25 + avoid + 600
    assert prompt / 4 + GroqProvider.max_output_tokens < 8000
