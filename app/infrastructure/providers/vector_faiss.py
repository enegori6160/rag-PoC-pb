from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.domain.models import Chunk
from app.core.providers.base import VectorStoreProvider


class FaissVectorStoreProvider(VectorStoreProvider):
    def __init__(self, index_dir: str, metric: str = "cosine") -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.index_dir / "faiss.index"
        self.meta_file = self.index_dir / "faiss_meta.json"
        self.metric = metric

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        vec = np.array(vectors, dtype=np.float32)
        dim = vec.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vec)
        faiss.write_index(index, str(self.index_file))

        meta = [{"chunk_id": c.chunk_id, "metadata": c.metadata} for c in chunks]
        self.meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if not self.index_file.exists() or not self.meta_file.exists():
            return []
        index = faiss.read_index(str(self.index_file))
        meta = json.loads(self.meta_file.read_text(encoding="utf-8"))
        q = np.array([query_vector], dtype=np.float32)
        scores, indices = index.search(q, max(top_k * 5, top_k))

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(meta):
                continue
            row = meta[idx]
            if metadata_filter and not _match_filter(row["metadata"], metadata_filter):
                continue
            results.append((row["chunk_id"], float(score)))
            if len(results) >= top_k:
                break
        return results


def _match_filter(source: dict[str, Any], flt: dict[str, Any]) -> bool:
    for k, v in flt.items():
        if source.get(k) != v:
            return False
    return True
