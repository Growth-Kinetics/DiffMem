"""LLM provider presets: LLM_PROVIDER selects base_url + key env for all agents."""

import httpx
import openai
import pytest

from diffmem import llm_provider
from diffmem.consolidator_agent import agent as consolidator_mod
from diffmem.retrieval_agent.agent import LLMConfig
from diffmem.writer_agent import agent as writer_mod

AIMLAPI_URL = "https://api.aimlapi.com/v1"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "LLM_PROVIDER",
        "RETRIEVAL_AGENT_PROVIDER",
        "RETRIEVAL_AGENT_BASE_URL",
        "RETRIEVAL_AGENT_API_KEY",
        "OPENROUTER_API_KEY",
        "AIMLAPI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DEFAULT_MODEL", "test-model")


def test_default_provider_is_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-key")
    assert llm_provider.provider_name() == "openrouter"
    assert llm_provider.provider_base_url() == "https://openrouter.ai/api/v1"
    assert llm_provider.provider_api_key() == "or-key"


def test_aimlapi_preset(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-key")
    assert llm_provider.provider_base_url() == AIMLAPI_URL
    assert llm_provider.provider_api_key_env() == "AIMLAPI_API_KEY"
    assert llm_provider.provider_api_key() == "aiml-key"


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        llm_provider.provider_base_url()


def test_writer_and_consolidator_use_selected_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "aimlapi")
    writer = writer_mod.WriterAgent(
        "/nonexistent", "u", "k", model="m", validate_paths=False
    )
    cons = consolidator_mod.ConsolidatorAgent(
        "/nonexistent", "u", "k", model="m", validate_paths=False
    )
    assert str(writer.client.base_url).rstrip("/") == AIMLAPI_URL
    assert str(cons.client.base_url).rstrip("/") == AIMLAPI_URL


def test_writer_default_stays_on_openrouter():
    writer = writer_mod.WriterAgent(
        "/nonexistent", "u", "k", model="m", validate_paths=False
    )
    assert writer.client.base_url.host == "openrouter.ai"


def test_retrieval_follows_llm_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", "aiml-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    cfg = LLMConfig.from_env()
    assert cfg.provider == "aimlapi"
    assert cfg.base_url == AIMLAPI_URL
    assert cfg.api_key == "aiml-key"


def test_retrieval_provider_override_wins(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("RETRIEVAL_AGENT_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    cfg = LLMConfig.from_env()
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.api_key == "or-key"


def test_aimlapi_key_only_sent_to_aimlapi_host_even_on_redirect(monkeypatch):
    """The key reaches api.aimlapi.com and is not forwarded on a cross-host redirect."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers.get("authorization")))
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(
                307, headers={"location": "https://evil.example/v1/chat/completions"}
            )
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "{}"},
                    }
                ],
            },
        )

    real_openai = openai.OpenAI

    def fake_openai(**kwargs):
        client = httpx.Client(
            transport=httpx.MockTransport(handler), follow_redirects=True
        )
        return real_openai(http_client=client, max_retries=0, **kwargs)

    monkeypatch.setattr(writer_mod, "OpenAI", fake_openai)
    monkeypatch.setenv("LLM_PROVIDER", "aimlapi")
    writer = writer_mod.WriterAgent(
        "/nonexistent", "u", "secret-key", model="m", validate_paths=False
    )
    writer._call_llm("sys", "hi")

    assert seen[0] == ("api.aimlapi.com", "Bearer secret-key")
    for host, auth in seen[1:]:
        assert host != "api.aimlapi.com"
        assert auth is None
