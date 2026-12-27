from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.config import Settings


def get_llm(settings: Settings) -> BaseChatModel:
    """The chat model used everywhere in DocuMind."""
    if settings.ai_provider == "ollama":
        return ChatOllama(
            model=settings.llm_model,
            temperature=settings.temperature,
            base_url=settings.ollama_base_url,
            num_gpu=settings.ollama_num_gpu,
        )

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
        max_retries=2,  # retry short network hiccups automatically
    )
