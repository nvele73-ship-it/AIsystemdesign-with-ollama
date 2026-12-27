from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    """The embedding model used everywhere in DocuMind (text → vector)."""
    if settings.ai_provider == "ollama":
        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )

    return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
