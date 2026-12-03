from __future__ import annotations

from sentence_transformers import SentenceTransformer

from app.core.providers.base import EmbeddingProvider


class E5EmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        vectors = self.model.encode(prefixed, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self.model.encode([f"query: {query}"], normalize_embeddings=True)
        return vector[0].tolist()
