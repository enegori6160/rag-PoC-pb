from __future__ import annotations

import csv
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.core.domain.models import Chunk
from app.core.services.chunking_service import ChunkingService


class DocumentService:
    def __init__(self, chunking_service: ChunkingService) -> None:
        self.chunking_service = chunking_service

    def parse_uploaded_file(self, file_name: str, raw: bytes) -> tuple[str, str, dict[str, Any]]:
        suffix = Path(file_name).suffix.lower()
        doc_id = str(uuid.uuid4())
        meta = {"source": file_name, "doc_type": suffix.lstrip(".") or "txt"}

        if suffix in {".txt", ".md"}:
            text = raw.decode("utf-8", errors="ignore")
        elif suffix == ".pdf":
            text, extractor = self._extract_pdf_text(raw)
            meta["extractor"] = extractor
            if not text.strip():
                meta["parse_warning"] = "pdf_text_extraction_failed"
        elif suffix == ".csv":
            text = self._csv_to_text(raw)
        elif suffix == ".json":
            text = self._faq_json_to_text(raw)
        else:
            text = raw.decode("utf-8", errors="ignore")

        return doc_id, text, meta

    def build_chunks(
        self,
        document_id: str,
        text: str,
        strategy: str,
        chunk_size: int,
        overlap: int,
        metadata: dict[str, Any],
    ) -> list[Chunk]:
        return self.chunking_service.chunk(
            document_id=document_id,
            text=text,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap,
            metadata=metadata,
        )

    def load_sample_records(self) -> list[tuple[str, str, dict[str, Any]]]:
        samples = [
            (
                "sample-faq-1",
                "RAGとは何ですか？\nRAGは検索で得た文脈を使ってLLM回答を補強する手法です。",
                {"source": "sample", "doc_type": "faq", "tag": "rag"},
            ),
            (
                "sample-faq-2",
                "Hybrid Searchとは？\nBM25とベクトル検索を組み合わせて再現率と精度を両立します。",
                {"source": "sample", "doc_type": "faq", "tag": "search"},
            ),
            (
                "sample-faq-3",
                "Chunk sizeはどう決める？\n最初は300〜500文字程度を基準にし、回答精度と遅延を見ながら調整します。",
                {"source": "sample", "doc_type": "faq", "tag": "chunking"},
            ),
            (
                "sample-faq-4",
                "Overlapは必要ですか？\n文脈の切れ目を補うために20〜80文字程度の重なりを持たせると安定します。",
                {"source": "sample", "doc_type": "faq", "tag": "chunking"},
            ),
            (
                "sample-faq-5",
                "Rerankはいつ有効化する？\n上位候補の関連性を改善したい時に有効ですが、追加計算コストが発生します。",
                {"source": "sample", "doc_type": "faq", "tag": "rerank"},
            ),
            (
                "sample-faq-6",
                "Metadata Filterの利点は？\n部署や日付などで対象文書を絞り込み、ノイズを減らせます。",
                {"source": "sample", "doc_type": "faq", "tag": "metadata"},
            ),
            (
                "sample-faq-7",
                "Embeddingモデルは何で比較する？\n検索精度、処理速度、メモリ使用量、ドメイン適合性を比較します。",
                {"source": "sample", "doc_type": "faq", "tag": "embedding"},
            ),
            (
                "sample-faq-8",
                "評価指標は何を使う？\nRecall@KやMRRに加えて、回答の正確性を人手評価で確認します。",
                {"source": "sample", "doc_type": "faq", "tag": "evaluation"},
            ),
            (
                "sample-faq-9",
                "ハルシネーション対策は？\n根拠チャンクを明示し、根拠が不足する場合は不明回答を返す設計にします。",
                {"source": "sample", "doc_type": "faq", "tag": "safety"},
            ),
            (
                "sample-faq-10",
                "実験ログに最低限必要な項目は？\nquery、検索モード、topK、使用モデル、latency、回答、取得チャンクです。",
                {"source": "sample", "doc_type": "faq", "tag": "logging"},
            ),
        ]
        return samples

    def _csv_to_text(self, raw: bytes) -> str:
        content = raw.decode("utf-8", errors="ignore")
        rows = csv.reader(io.StringIO(content))
        return "\n".join([" | ".join(r) for r in rows])

    def _faq_json_to_text(self, raw: bytes) -> str:
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        lines: list[str] = []
        if isinstance(data, list):
            for item in data:
                q = item.get("question", "")
                a = item.get("answer", "")
                lines.append(f"Q: {q}\nA: {a}")
        elif isinstance(data, dict):
            for k, v in data.items():
                lines.append(f"Q: {k}\nA: {v}")
        return "\n\n".join(lines)

    def _extract_pdf_text(self, raw: bytes) -> tuple[str, str]:
        pypdf_text = self._extract_pdf_text_with_pypdf(raw)
        pypdf_score = self._pdf_text_score(pypdf_text)
        best_text = pypdf_text
        best_score = pypdf_score
        best_extractor = "pypdf"

        pymupdf_text = self._extract_pdf_text_with_pymupdf(raw)
        if pymupdf_text is not None:
            pymupdf_score = self._pdf_text_score(pymupdf_text)
            if pymupdf_score > best_score:
                best_text = pymupdf_text
                best_score = pymupdf_score
                best_extractor = "pymupdf"

        if best_score < 30:
            return "", best_extractor
        return best_text, best_extractor

    def _extract_pdf_text_with_pypdf(self, raw: bytes) -> str:
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""

    def _extract_pdf_text_with_pymupdf(self, raw: bytes) -> str | None:
        try:
            import fitz  # type: ignore
        except Exception:
            return None

        try:
            with fitz.open(stream=raw, filetype="pdf") as doc:
                return "\n".join(page.get_text("text") or "" for page in doc)
        except Exception:
            return None

    def _pdf_text_score(self, text: str) -> int:
        compact = re.sub(r"\s+", "", text)
        if not compact:
            return 0
        length_score = len(compact)
        japanese_chars = len(re.findall(r"[ぁ-んァ-ン一-龯]", compact))
        bad_chars = compact.count("\ufffd") + compact.count("□")
        return length_score + (japanese_chars * 2) - (bad_chars * 10)
