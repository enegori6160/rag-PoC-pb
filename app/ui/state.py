from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.services.answer_service import AnswerService
from app.core.services.document_service import DocumentService
from app.core.services.experiment_agent import ExperimentAgentService
from app.core.services.experiment_service import ExperimentService
from app.core.services.retrieval_service import RetrievalService


@dataclass
class AppServices:
    document_service: DocumentService
    retrieval_service: RetrievalService
    answer_service: AnswerService
    experiment_service: ExperimentService
    experiment_agent_service: ExperimentAgentService
    config: dict[str, Any]
