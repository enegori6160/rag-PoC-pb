from __future__ import annotations

import math
import re
from typing import Iterable

from app.core.domain.models import RetrievalItem
from app.core.providers.base import EmbeddingProvider


class EvaluationService:
    def __init__(self, embedding_provider: EmbeddingProvider) -> None:
        self.embedding = embedding_provider
        self._ja_en_stopwords = {
            "こと",
            "ため",
            "よう",
            "です",
            "ます",
            "する",
            "して",
            "ある",
            "いる",
            "the",
            "and",
            "for",
            "with",
            "from",
            "that",
            "this",
            "what",
            "when",
            "where",
            "which",
            "have",
            "has",
            "into",
        }

    def evaluate(self, query: str, answer: str, retrieved_items: list[RetrievalItem]) -> dict[str, float]:
        context_text = "\n".join(i.text for i in retrieved_items)
        return {
            "answer_relevancy": self._answer_relevancy(query, answer),
            "faithfulness": self._faithfulness(answer, retrieved_items),
            "context_recall": self._context_recall(query, context_text),
            "context_precision": self._context_precision(query, retrieved_items),
        }

    def _answer_relevancy(self, query: str, answer: str) -> float:
        if not query.strip() or not answer.strip():
            return 0.0
        try:
            qv = self.embedding.embed_query(query)
            av = self.embedding.embed_query(answer)
        except Exception:
            return 0.0
        return self._cosine_sim_01(qv, av)

    def _faithfulness(self, answer: str, retrieved_items: list[RetrievalItem]) -> float:
        statements = [s for s in self._split_sentences(answer) if self._tokens(s)]
        if not statements:
            return 0.0
        if not retrieved_items:
            return 0.0

        supported = 0
        for sentence in statements:
            sentence_tokens = self._tokens(sentence)
            if not sentence_tokens:
                continue
            if any(self._token_recall(sentence_tokens, self._tokens(item.text)) >= 0.35 for item in retrieved_items):
                supported += 1
        return self._clamp01(supported / max(len(statements), 1))

    def _context_recall(self, query: str, context_text: str) -> float:
        query_tokens = self._tokens(query)
        context_tokens = self._tokens(context_text)
        return self._token_recall(query_tokens, context_tokens)

    def _context_precision(self, query: str, retrieved_items: list[RetrievalItem]) -> float:
        query_tokens = self._tokens(query)
        if not query_tokens or not retrieved_items:
            return 0.0
        hits = 0
        for item in retrieved_items:
            if self._token_recall(query_tokens, self._tokens(item.text)) >= 0.2:
                hits += 1
        return self._clamp01(hits / len(retrieved_items))

    def _split_sentences(self, text: str) -> list[str]:
        parts = re.split(r"(?:[。！？!?]+|\n+)", text)
        return [p.strip() for p in parts if p.strip()]

    def _tokens(self, text: str) -> set[str]:
        raw = re.findall(r"[A-Za-z0-9ぁ-んァ-ン一-龯]{2,}", text.lower())
        return {t for t in raw if t not in self._ja_en_stopwords}

    def _token_recall(self, source: Iterable[str], target: Iterable[str]) -> float:
        source_set = set(source)
        target_set = set(target)
        if not source_set:
            return 0.0
        return self._clamp01(len(source_set & target_set) / len(source_set))

    def _cosine_sim_01(self, a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        cosine = dot / (norm_a * norm_b)
        return self._clamp01((cosine + 1.0) / 2.0)

    def _clamp01(self, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

