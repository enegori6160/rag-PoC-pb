from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.core.domain.models import Chunk, RetrievalItem


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, query: str, context_chunks: list[RetrievalItem], mode: str) -> str:
        raise NotImplementedError


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        raise NotImplementedError


class VectorStoreProvider(ABC):
    @abstractmethod
    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        raise NotImplementedError


class RerankerProvider(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievalItem], top_k: int) -> list[RetrievalItem]:
        raise NotImplementedError
