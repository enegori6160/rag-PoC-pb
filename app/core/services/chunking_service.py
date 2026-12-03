from __future__ import annotations

import re
import uuid
from typing import Any

from app.core.domain.models import Chunk


class ChunkingService:
    def chunk(
        self,
        document_id: str,
        text: str,
        strategy: str,
        chunk_size: int,
        overlap: int,
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        metadata = metadata or {}
        if strategy == "none":
            segments = [text]
        elif strategy == "qa":
            segments = self._qa_segments(text)
        elif strategy == "heading":
            segments = self._heading_segments(text)
        elif strategy == "semantic":
            segments = self._semantic_segments(text, chunk_size)
        else:
            segments = self._fixed_segments(text, chunk_size, overlap)

        chunks: list[Chunk] = []
        for idx, seg in enumerate(segments):
            if not seg.strip():
                continue
            chunk_md = {**metadata, "chunk_index": idx, "strategy": strategy}
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    text=seg.strip(),
                    metadata=chunk_md,
                )
            )
        return chunks

    def _fixed_segments(self, text: str, size: int, overlap: int) -> list[str]:
        if size <= 0:
            return [text]
        out: list[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            out.append(text[start:end])
            start = max(start + size - max(overlap, 0), end)
        return out

    def _heading_segments(self, text: str) -> list[str]:
        parts = re.split(r"\n(?=#|##|###|\d+\.|[A-Z][^\n]{0,50}:)", text)
        return [p for p in parts if p.strip()]

    def _semantic_segments(self, text: str, approx_size: int) -> list[str]:
        sents = re.split(r"(?<=[。！？.!?])\s+", text)
        chunks: list[str] = []
        buf = ""
        for s in sents:
            if len(buf) + len(s) <= approx_size:
                buf = f"{buf} {s}".strip()
            else:
                if buf:
                    chunks.append(buf)
                buf = s
        if buf:
            chunks.append(buf)
        return chunks or [text]

    def _qa_segments(self, text: str) -> list[str]:
        # FAQ-like input created by _faq_json_to_text is formatted as repeated "Q: ...\nA: ..."
        parts = re.split(r"\n\s*\n(?=Q:\s)", text)
        out = [p.strip() for p in parts if p.strip()]
        return out or [text]
