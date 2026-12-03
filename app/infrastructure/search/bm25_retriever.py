from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.core.domain.models import Chunk

# Hiragana, Katakana, CJK Unified Ideographs, CJK compatibility ideographs.
_CJK_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]+")
_ALNUM_RUN = re.compile(r"[a-z0-9]+")


class BM25Retriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def rebuild(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        corpus = [self._tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(self._tokenize(query))
        idx_score = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._chunks[i].chunk_id, float(s)) for i, s in idx_score]

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize for BM25 term matching.

        Whitespace splitting alone leaves whole Japanese sentences as a single
        token (no word boundaries), so every doc/query pair ends up with zero
        overlap and BM25 degenerates into returning corpus order. CJK runs are
        tokenized as character bigrams (a common no-dependency stand-in for
        proper morphological analysis); ASCII alphanumerics keep whole-word
        tokens so exact codes like "CM-300" or "E01" still match precisely.
        """
        lowered = text.lower()
        tokens: list[str] = []
        tokens.extend(_ALNUM_RUN.findall(lowered))
        for run in _CJK_RUN.findall(lowered):
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        return tokens
