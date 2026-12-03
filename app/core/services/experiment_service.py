from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.domain.models import ExperimentResult
from app.core.services.answer_service import AnswerService
from app.core.services.evaluation_service import EvaluationService
from app.core.services.retrieval_service import RetrievalService
from app.infrastructure.storage.sqlite_repo import SQLiteRepository, retrieval_items_to_json


class ExperimentService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        answer_service: AnswerService,
        evaluation_service: EvaluationService,
        repository: SQLiteRepository,
        provider_signature: dict[str, str],
    ) -> None:
        self.retrieval_service = retrieval_service
        self.answer_service = answer_service
        self.evaluation_service = evaluation_service
        self.repo = repository
        self.provider_signature = provider_signature

    def run(
        self,
        query: str,
        retrieval_mode: str,
        top_k: int,
        metadata_filter: dict[str, Any] | None,
        rerank: bool,
        answer_mode: str,
        config_snapshot: dict[str, Any],
        hybrid_alpha: float,
        use_hyde: bool = False,
        hyde_weight: float = 1.0,
        min_score_ratio: float | None = None,
    ) -> ExperimentResult:
        started = time.perf_counter()
        ret = self.retrieval_service.retrieve(
            query=query,
            mode=retrieval_mode,
            top_k=top_k,
            metadata_filter=metadata_filter,
            rerank=rerank,
            hybrid_alpha=hybrid_alpha,
            use_hyde=use_hyde,
            hyde_weight=hyde_weight,
        )
        answer, gen_ms = self.answer_service.answer(
            query=query, items=ret.items, mode=answer_mode, min_score_ratio=min_score_ratio
        )
        evaluation_metrics = self.evaluation_service.evaluate(query=query, answer=answer, retrieved_items=ret.items)
        total_ms = (time.perf_counter() - started) * 1000

        self.repo.save_log(
            {
                "id": str(uuid.uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "rerank_enabled": rerank,
                "answer_mode": answer_mode,
                "llm_provider": self.provider_signature["llm_provider"],
                "llm_model": self.provider_signature["llm_model"],
                "embedding_provider": self.provider_signature["embedding_provider"],
                "vector_store_provider": self.provider_signature["vector_store_provider"],
                "retrieved_chunks": retrieval_items_to_json(ret.items),
                "answer": answer,
                "latency_ms": total_ms,
                "retrieval_latency_ms": ret.latency_ms,
                "generation_latency_ms": gen_ms,
                "evaluation_metrics": evaluation_metrics,
                "config_snapshot": config_snapshot,
            }
        )

        return ExperimentResult(
            query=query,
            retrieval=ret,
            answer=answer,
            answer_mode=answer_mode,
            generation_latency_ms=gen_ms,
            total_latency_ms=total_ms,
            evaluation_metrics=evaluation_metrics,
            config_snapshot=config_snapshot,
        )
