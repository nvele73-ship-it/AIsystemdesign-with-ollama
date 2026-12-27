import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm


def test_defaults(settings):
    assert settings.app_name == "DocuMind"
    assert settings.ai_provider == "openai"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.temperature == 0.0


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("TEMPERATURE", "0.5")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "gpt-4o"
    assert settings.temperature == 0.5


def test_bad_values_fail_early(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "very hot")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_unknown_ai_provider_fails_early():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_provider="unknown")


def test_api_key_is_hidden_when_printed(settings):
    assert "sk-test" not in str(settings)
    assert "sk-test" not in repr(settings.openai_api_key)


def test_get_llm_uses_settings(settings):
    llm = get_llm(settings)  # builds the client only; no API call is made
    assert llm.model_name == settings.llm_model
    assert llm.temperature == settings.temperature


def test_ollama_provider_uses_local_models(monkeypatch):
    settings = Settings(
        _env_file=None,
        ai_provider="ollama",
        llm_model="qwen3:4b",
        embedding_model="nomic-embed-text",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_num_gpu=0,
    )
    llm_options = {}
    embedding_options = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            llm_options.update(kwargs)

    class FakeOllamaEmbeddings:
        def __init__(self, **kwargs):
            embedding_options.update(kwargs)

    monkeypatch.setattr("app.providers.llm.ChatOllama", FakeChatOllama)
    monkeypatch.setattr("app.providers.embeddings.OllamaEmbeddings", FakeOllamaEmbeddings)

    get_llm(settings)
    get_embeddings(settings)

    assert llm_options == {
        "model": "qwen3:4b",
        "temperature": settings.temperature,
        "base_url": settings.ollama_base_url,
        "num_gpu": 0,
    }
    assert embedding_options == {
        "model": "nomic-embed-text",
        "base_url": settings.ollama_base_url,
    }
