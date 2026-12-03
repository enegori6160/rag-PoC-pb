from __future__ import annotations

from typing import Any

from app.core.providers.base import EmbeddingProvider, LLMProvider, RerankerProvider, VectorStoreProvider
from app.infrastructure.providers.embedding_e5 import E5EmbeddingProvider
from app.infrastructure.providers.llm_ollama import OllamaLLMProvider
from app.infrastructure.providers.reranker_simple import SimpleRerankerProvider
from app.infrastructure.providers.vector_faiss import FaissVectorStoreProvider


class ProviderFactory:
    @staticmethod
    def create_llm(cfg: dict[str, Any]) -> LLMProvider:
        provider = cfg["provider"]
        if provider == "ollama":
            return OllamaLLMProvider(model=cfg["model"], base_url=cfg["base_url"])
        raise ValueError(f"Unsupported LLM provider: {provider}")

    @staticmethod
    def create_embedding(cfg: dict[str, Any]) -> EmbeddingProvider:
        provider = cfg["provider"]
        if provider == "e5_local":
            return E5EmbeddingProvider(model_name=cfg["model"])
        raise ValueError(f"Unsupported embedding provider: {provider}")

    @staticmethod
    def create_vector_store(cfg: dict[str, Any], index_dir: str) -> VectorStoreProvider:
        provider = cfg["provider"]
        if provider == "faiss":
            return FaissVectorStoreProvider(index_dir=index_dir, metric=cfg.get("metric", "cosine"))
        raise ValueError(f"Unsupported vector store provider: {provider}")

    @staticmethod
    def create_reranker(cfg: dict[str, Any]) -> RerankerProvider:
        provider = cfg["provider"]
        if provider == "simple":
            return SimpleRerankerProvider()
        raise ValueError(f"Unsupported reranker provider: {provider}")
