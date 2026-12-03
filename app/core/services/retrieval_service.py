from __future__ import annotations

import time
from typing import Any

from app.core.domain.models import RetrievalItem, RetrievalResult
from app.core.providers.base import EmbeddingProvider, LLMProvider, RerankerProvider, VectorStoreProvider
from app.infrastructure.search.bm25_retriever import BM25Retriever
from app.infrastructure.storage.sqlite_repo import SQLiteRepository


class RetrievalService:
    def __init__(
        self,
        repository: SQLiteRepository,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStoreProvider,
        reranker: RerankerProvider,
        bm25: BM25Retriever,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.repo = repository
        self.embedding = embedding_provider
        self.vector_store = vector_store
        self.reranker = reranker
        self.bm25 = bm25
        self.llm = llm_provider

    def rebuild_indexes(self) -> None:
        chunks = self.repo.list_chunks()
        self.bm25.rebuild(chunks)
        vectors = self.embedding.embed_documents([c.text for c in chunks]) if chunks else []
        self.vector_store.rebuild(chunks, vectors)

    def _hypothetical_doc(self, query: str) -> str:
        if self.llm is None:
            return query
        try:
            return self.llm.generate(query, [], "hyde")
        except Exception:
            return query

    def _query_vector(self, query: str, hyde_query: str | None, hyde_weight: float) -> list[float]:
        """検索に使うクエリ埋め込みを返す。

        HyDE有効時は仮想回答と元クエリの埋め込みを hyde_weight : (1 - hyde_weight)
        で合成する。仮想回答が質問の意図から外れても元クエリ側が検索を支えるため、
        小型LLMでのHyDE誤誘導を緩和できる。weight=1.0 は従来どおり仮想回答のみ。
        """
        if hyde_query is None:
            return self.embedding.embed_query(query)
        w = max(0.0, min(1.0, hyde_weight))
        if w >= 1.0:
            return self.embedding.embed_query(hyde_query)
        if w <= 0.0:
            return self.embedding.embed_query(query)
        hv = self.embedding.embed_query(hyde_query)
        qv = self.embedding.embed_query(query)
        return [w * h + (1 - w) * q for h, q in zip(hv, qv)]

    def retrieve(
        self,
        query: str,
        mode: str,
        top_k: int,
        metadata_filter: dict[str, Any] | None,
        rerank: bool,
        hybrid_alpha: float = 0.5,
        use_hyde: bool = False,
        hyde_weight: float = 1.0,
    ) -> RetrievalResult:
        started = time.perf_counter()
        chunk_map = self.repo.get_chunk_map()

        hyde_query: str | None = None
        if use_hyde and mode in {"vector", "hybrid"}:
            hyde_query = self._hypothetical_doc(query)
        embed_text = hyde_query if hyde_query is not None else query

        if mode == "bm25":
            raw = self.bm25.search(query, top_k=top_k)
        elif mode == "vector":
            qv = self._query_vector(query, hyde_query, hyde_weight)
            raw = self.vector_store.search(qv, top_k=top_k, metadata_filter=metadata_filter)
        else:
            qv = self._query_vector(query, hyde_query, hyde_weight)
            raw = self._hybrid(embed_text, qv, top_k, metadata_filter, hybrid_alpha)

        items: list[RetrievalItem] = []
        for chunk_id, score in raw:
            chunk = chunk_map.get(chunk_id)
            if not chunk:
                continue
            if metadata_filter and not all(chunk.metadata.get(k) == v for k, v in metadata_filter.items()):
                continue
            items.append(
                RetrievalItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    score=float(score),
                    text=chunk.text,
                    metadata=chunk.metadata,
                )
            )

        if rerank:
            items = self.reranker.rerank(query=query, candidates=items, top_k=top_k)
        else:
            items = sorted(items, key=lambda x: x.score, reverse=True)[:top_k]

        elapsed = (time.perf_counter() - started) * 1000
        return RetrievalResult(items=items, latency_ms=elapsed, mode=mode, hyde_query=hyde_query)

    def _hybrid(
        self,
        query: str,
        query_vector: list[float],
        top_k: int,
        metadata_filter: dict[str, Any] | None,
        alpha: float,
    ) -> list[tuple[str, float]]:
        bm25_hits = self.bm25.search(query, top_k=top_k * 3)
        vec_hits = self.vector_store.search(query_vector, top_k=top_k * 3, metadata_filter=metadata_filter)

        bm25_max = max((s for _, s in bm25_hits), default=1.0)
        vec_max = max((s for _, s in vec_hits), default=1.0)

        merged: dict[str, float] = {}
        for cid, s in bm25_hits:
            merged[cid] = merged.get(cid, 0.0) + alpha * (s / bm25_max if bm25_max else 0.0)
        for cid, s in vec_hits:
            merged[cid] = merged.get(cid, 0.0) + (1 - alpha) * (s / vec_max if vec_max else 0.0)

        return sorted(merged.items(), key=lambda x: x[1], reverse=True)[:top_k]
