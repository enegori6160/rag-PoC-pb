from __future__ import annotations

import time

from app.core.domain.models import RetrievalItem
from app.core.providers.base import LLMProvider


class AnswerService:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm = llm_provider

    def answer(
        self,
        query: str,
        items: list[RetrievalItem],
        mode: str,
        min_score_ratio: float | None = None,
    ) -> tuple[str, float]:
        started = time.perf_counter()
        context_items = self._filter_by_score(items, min_score_ratio)
        response = self.llm.generate(query=query, context_chunks=context_items, mode=mode)
        elapsed = (time.perf_counter() - started) * 1000
        return response, elapsed

    def _filter_by_score(self, items: list[RetrievalItem], min_score_ratio: float | None) -> list[RetrievalItem]:
        """1位スコアに対する相対閾値で低スコア文書を回答材料から除外する。

        スコアの絶対値は検索方式（BM25/ベクトル/ハイブリッド）で尺度が異なるため、
        相対比較にしている。None または 0 以下なら無効（全件使用＝従来動作）。
        1位の文書は常に残す。
        """
        if not items or min_score_ratio is None or min_score_ratio <= 0.0:
            return items
        top_score = max(item.score for item in items)
        if top_score <= 0.0:
            return items
        threshold = top_score * min(min_score_ratio, 1.0)
        filtered = [item for item in items if item.score >= threshold]
        return filtered if filtered else [max(items, key=lambda i: i.score)]
