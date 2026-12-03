from __future__ import annotations

from app.core.domain.models import RetrievalItem
from app.core.providers.base import RerankerProvider


class SimpleRerankerProvider(RerankerProvider):
    def rerank(self, query: str, candidates: list[RetrievalItem], top_k: int) -> list[RetrievalItem]:
        terms = set(query.lower().split())

        def gain(item: RetrievalItem) -> float:
            hit = sum(1 for t in terms if t in item.text.lower())
            return item.score + (0.02 * hit)

        ranked = sorted(candidates, key=gain, reverse=True)
        return ranked[:top_k]
