from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalItem:
    chunk_id: str
    document_id: str
    score: float
    text: str
    metadata: dict[str, Any]


@dataclass
class RetrievalResult:
    items: list[RetrievalItem]
    latency_ms: float
    mode: str
    hyde_query: str | None = None


@dataclass
class ExperimentResult:
    query: str
    retrieval: RetrievalResult
    answer: str
    answer_mode: str
    generation_latency_ms: float
    total_latency_ms: float
    evaluation_metrics: dict[str, float]
    config_snapshot: dict[str, Any]
