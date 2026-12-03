from __future__ import annotations

import statistics
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.domain.models import RetrievalItem
from app.core.services.answer_service import AnswerService
from app.core.services.evaluation_service import EvaluationService
from app.core.services.retrieval_service import RetrievalService
from app.infrastructure.storage.sqlite_repo import SQLiteRepository, retrieval_items_to_json


class ExperimentAgentService:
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
        answer_mode: str,
        metadata_filter: dict[str, Any] | None,
        base_config_snapshot: dict[str, Any],
        max_iterations: int = 4,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        query_profile = self._analyze_query(query)
        candidates = self._candidate_configs(query_profile=query_profile, metadata_filter=metadata_filter)

        trials: list[dict[str, Any]] = []
        best_trial: dict[str, Any] | None = None

        for i, config in enumerate(candidates[:max_iterations]):
            trial_started = time.perf_counter()
            retrieval = self.retrieval_service.retrieve(
                query=query,
                mode=config["retrieval_mode"],
                top_k=config["top_k"],
                metadata_filter=config.get("metadata_filter"),
                rerank=config["rerank"],
                hybrid_alpha=config["hybrid_alpha"],
                use_hyde=config["use_hyde"],
            )
            answer, gen_ms = self.answer_service.answer(query=query, items=retrieval.items, mode=answer_mode)
            eval_metrics = self.evaluation_service.evaluate(query=query, answer=answer, retrieved_items=retrieval.items)

            avg_retrieval_score = statistics.fmean([item.score for item in retrieval.items]) if retrieval.items else 0.0
            diversity_bonus = self._diversity_bonus(retrieval.items)
            answer_confidence = eval_metrics.get("answer_relevancy", 0.0)
            composite = avg_retrieval_score + diversity_bonus + answer_confidence
            trial_ms = (time.perf_counter() - trial_started) * 1000

            trial = {
                "iteration": i + 1,
                "config": config,
                "answer": answer,
                "retrieval_mode": config["retrieval_mode"],
                "top_k": config["top_k"],
                "rerank": config["rerank"],
                "use_hyde": config["use_hyde"],
                "hybrid_alpha": config["hybrid_alpha"],
                "metadata_filter": config.get("metadata_filter"),
                "metrics": {
                    "avg_retrieval_score": round(avg_retrieval_score, 6),
                    "diversity_bonus": round(diversity_bonus, 6),
                    "answer_confidence": round(answer_confidence, 6),
                    "composite_score": round(composite, 6),
                    **eval_metrics,
                },
                "latency_ms": {
                    "trial": trial_ms,
                    "retrieval": retrieval.latency_ms,
                    "generation": gen_ms,
                },
                "retrieved_count": len(retrieval.items),
                "retrieved_chunks": retrieval_items_to_json(retrieval.items),
                "hyde_query": retrieval.hyde_query,
            }
            trials.append(trial)
            self._log_trial(
                query=query,
                answer_mode=answer_mode,
                trial=trial,
                config_snapshot={**base_config_snapshot, "agent_mode": True, "agent_iteration": i + 1},
            )

            if best_trial is None or trial["metrics"]["composite_score"] > best_trial["metrics"]["composite_score"]:
                best_trial = trial

        total_ms = (time.perf_counter() - started) * 1000
        if best_trial is None:
            return {
                "answer": "",
                "best_config": {},
                "trials": [],
                "reasoning": "No retrieval candidates were executed.",
            }

        final_payload = {
            "answer": best_trial["answer"],
            "best_config": best_trial["config"],
            "trials": trials,
            "reasoning": self._build_reasoning(query_profile, best_trial, trials),
            "best_trial": best_trial,
            "total_latency_ms": total_ms,
            "answer_mode": answer_mode,
            "query": query,
            "evaluation_metrics": best_trial["metrics"],
            "generation_latency_ms": best_trial["latency_ms"]["generation"],
            "retrieval_latency_ms": best_trial["latency_ms"]["retrieval"],
            "config_snapshot": {
                **base_config_snapshot,
                "agent_mode": True,
                "agent_iterations": len(trials),
                "selected_iteration": best_trial["iteration"],
            },
        }

        self._log_final_selection(query=query, answer_mode=answer_mode, payload=final_payload)
        return final_payload

    def _analyze_query(self, query: str) -> dict[str, Any]:
        token_count = len(query.split())
        has_boolean = any(op in query.lower() for op in [" and ", " or ", " not "])
        needs_semantics = any(t in query.lower() for t in ["why", "how", "strategy", "improve", "比較", "改善"])
        return {
            "token_count": token_count,
            "has_boolean": has_boolean,
            "needs_semantics": needs_semantics,
            "is_short_query": token_count <= 5,
        }

    def _candidate_configs(
        self,
        query_profile: dict[str, Any],
        metadata_filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        top_k_base = 4 if query_profile["is_short_query"] else 6
        first_mode = "hybrid" if query_profile["needs_semantics"] else "bm25"
        return [
            {
                "retrieval_mode": first_mode,
                "top_k": top_k_base,
                "rerank": False,
                "use_hyde": False,
                "hybrid_alpha": 0.5,
                "metadata_filter": metadata_filter,
            },
            {
                "retrieval_mode": "hybrid",
                "top_k": top_k_base + 2,
                "rerank": True,
                "use_hyde": True,
                "hybrid_alpha": 0.35,
                "metadata_filter": metadata_filter,
            },
            {
                "retrieval_mode": "vector",
                "top_k": top_k_base + 1,
                "rerank": True,
                "use_hyde": True,
                "hybrid_alpha": 0.5,
                "metadata_filter": metadata_filter,
            },
            {
                "retrieval_mode": "bm25",
                "top_k": top_k_base + 2,
                "rerank": True,
                "use_hyde": False,
                "hybrid_alpha": 0.5,
                "metadata_filter": metadata_filter,
            },
        ]

    def _diversity_bonus(self, items: list[RetrievalItem]) -> float:
        if not items:
            return 0.0
        doc_ids = [item.document_id for item in items if item.document_id]
        if not doc_ids:
            return 0.0
        unique_ratio = len(set(doc_ids)) / len(doc_ids)
        return round(min(unique_ratio * 0.25, 0.25), 6)

    def _build_reasoning(self, query_profile: dict[str, Any], best_trial: dict[str, Any], trials: list[dict[str, Any]]) -> str:
        return (
            f"Profile(short={query_profile['is_short_query']}, semantics={query_profile['needs_semantics']}) "
            f"→ selected iteration {best_trial['iteration']} "
            f"({best_trial['retrieval_mode']}, top_k={best_trial['top_k']}, rerank={best_trial['rerank']}, "
            f"hyde={best_trial['use_hyde']}) with composite score {best_trial['metrics']['composite_score']:.4f} "
            f"across {len(trials)} trials."
        )

    def _log_trial(self, query: str, answer_mode: str, trial: dict[str, Any], config_snapshot: dict[str, Any]) -> None:
        self.repo.save_log(
            {
                "id": str(uuid.uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "retrieval_mode": trial["retrieval_mode"],
                "top_k": trial["top_k"],
                "rerank_enabled": trial["rerank"],
                "answer_mode": answer_mode,
                "llm_provider": self.provider_signature["llm_provider"],
                "llm_model": self.provider_signature["llm_model"],
                "embedding_provider": self.provider_signature["embedding_provider"],
                "vector_store_provider": self.provider_signature["vector_store_provider"],
                "retrieved_chunks": trial["retrieved_chunks"],
                "answer": trial["answer"],
                "latency_ms": trial["latency_ms"]["trial"],
                "retrieval_latency_ms": trial["latency_ms"]["retrieval"],
                "generation_latency_ms": trial["latency_ms"]["generation"],
                "evaluation_metrics": trial["metrics"],
                "config_snapshot": {
                    **config_snapshot,
                    "agent_trial": {
                        "iteration": trial["iteration"],
                        "config": trial["config"],
                    },
                },
            }
        )

    def _log_final_selection(self, query: str, answer_mode: str, payload: dict[str, Any]) -> None:
        best = payload["best_trial"]
        self.repo.save_log(
            {
                "id": str(uuid.uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "retrieval_mode": best["retrieval_mode"],
                "top_k": best["top_k"],
                "rerank_enabled": best["rerank"],
                "answer_mode": answer_mode,
                "llm_provider": self.provider_signature["llm_provider"],
                "llm_model": self.provider_signature["llm_model"],
                "embedding_provider": self.provider_signature["embedding_provider"],
                "vector_store_provider": self.provider_signature["vector_store_provider"],
                "retrieved_chunks": best["retrieved_chunks"],
                "answer": payload["answer"],
                "latency_ms": payload["total_latency_ms"],
                "retrieval_latency_ms": payload["retrieval_latency_ms"],
                "generation_latency_ms": payload["generation_latency_ms"],
                "evaluation_metrics": payload["evaluation_metrics"],
                "config_snapshot": {
                    **payload["config_snapshot"],
                    "agent_final_selection": {
                        "best_config": payload["best_config"],
                        "trial_count": len(payload["trials"]),
                        "reasoning": payload["reasoning"],
                    },
                },
            }
        )
