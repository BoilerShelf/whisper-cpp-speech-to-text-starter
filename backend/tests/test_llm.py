import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.config import Settings
from src.errors import LLMError, ProviderKeyMissingError
from src.llm import GroqLLMEngine, MockLLMEngine, create_llm_engine


def test_factory_auto_without_key_uses_mock():
    settings = Settings(LLM_PROVIDER="auto", GROQ_API_KEY="")
    engine = create_llm_engine(settings)
    assert isinstance(engine, MockLLMEngine)
    assert engine.provider_name == "mock"
    assert engine.generate_reply("hello") == "You said: hello"


def test_factory_auto_with_key_uses_groq():
    settings = Settings(LLM_PROVIDER="auto", GROQ_API_KEY="gsk_test_key")
    engine = create_llm_engine(settings)
    assert isinstance(engine, GroqLLMEngine)
    assert engine.provider_name == "groq"


def test_factory_mock_ignores_key():
    settings = Settings(LLM_PROVIDER="mock", GROQ_API_KEY="gsk_test_key")
    engine = create_llm_engine(settings)
    assert isinstance(engine, MockLLMEngine)


def test_factory_groq_without_key_raises_error():
    settings = Settings(LLM_PROVIDER="groq", GROQ_API_KEY="")
    with pytest.raises(ProviderKeyMissingError) as exc_info:
        create_llm_engine(settings)
    assert exc_info.value.code == "PROVIDER_KEY_MISSING"


@pytest.fixture
def fake_groq(monkeypatch):
    """Local HTTP server that stands in for the Groq API, so no test uses the network."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.requests.append((self.headers["Authorization"], json.loads(body)))
            payload = json.dumps(self.server.reply).encode("utf-8")
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.status = 200
    server.reply = _completion("Paris is the capital of France.")
    monkeypatch.setenv("GROQ_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def _completion(content: str) -> dict:
    return {
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_groq_engine_success(fake_groq):
    engine = GroqLLMEngine(api_key="gsk_test_key", model="openai/gpt-oss-120b")
    assert engine.generate_reply("What is the capital of France?") == (
        "Paris is the capital of France."
    )
    authorization, body = fake_groq.requests[0]
    assert authorization == "Bearer gsk_test_key"
    assert body["model"] == "openai/gpt-oss-120b"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][-1]["content"] == "What is the capital of France?"


@pytest.mark.parametrize(("status", "expected"), [(401, "GROQ_API_KEY"), (404, "404")])
def test_groq_engine_http_error_raises_llm_error(fake_groq, status: int, expected: str):
    fake_groq.status = status
    fake_groq.reply = {"error": {"message": "failed"}}
    with pytest.raises(LLMError) as exc_info:
        GroqLLMEngine(api_key="bad_key").generate_reply("hello")
    assert exc_info.value.code == "LLM_FAILED"
    assert expected in exc_info.value.message


@pytest.mark.parametrize("reply", [_completion(""), {"unexpected": True}])
def test_groq_engine_unusable_reply_raises_llm_error(fake_groq, reply: dict):
    fake_groq.reply = reply
    with pytest.raises(LLMError):
        GroqLLMEngine(api_key="gsk_test_key").generate_reply("hello")


def test_groq_engine_network_error_raises_llm_error(monkeypatch):
    # Port 9 on this machine has no listener, so the connection is refused
    monkeypatch.setenv("GROQ_API_BASE", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with pytest.raises(LLMError) as exc_info:
        GroqLLMEngine(api_key="gsk_test_key").generate_reply("hello")
    assert "Could not reach Groq API" in exc_info.value.message
