from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.core.domain.models import Chunk, RetrievalItem


class SQLiteRepository:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_logs (
                    id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    query TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    rerank_enabled INTEGER NOT NULL,
                    answer_mode TEXT NOT NULL,
                    llm_provider TEXT NOT NULL,
                    llm_model TEXT NOT NULL,
                    embedding_provider TEXT NOT NULL,
                    vector_store_provider TEXT NOT NULL,
                    retrieved_chunks TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    retrieval_latency_ms REAL NOT NULL,
                    generation_latency_ms REAL NOT NULL,
                    evaluation_metrics TEXT NOT NULL DEFAULT '{}',
                    config_snapshot TEXT NOT NULL
                )
                """
            )
            self._ensure_column(
                con,
                table="experiment_logs",
                column="evaluation_metrics",
                column_def="TEXT NOT NULL DEFAULT '{}'",
            )
            con.commit()

    def _ensure_column(
        self,
        con: sqlite3.Connection,
        table: str,
        column: str,
        column_def: str,
    ) -> None:
        existing = {c[1] for c in con.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_def}")

    def clear_chunks(self) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM chunks")
            con.commit()

    def save_chunks(self, chunks: list[Chunk]) -> None:
        with self._connect() as con:
            con.executemany(
                "INSERT OR REPLACE INTO chunks(chunk_id, document_id, text, metadata) VALUES(?, ?, ?, ?)",
                [
                    (c.chunk_id, c.document_id, c.text, json.dumps(c.metadata, ensure_ascii=False))
                    for c in chunks
                ],
            )
            con.commit()

    def list_chunks(self) -> list[Chunk]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT chunk_id, document_id, text, metadata FROM chunks"
            ).fetchall()
        return [
            Chunk(chunk_id=r[0], document_id=r[1], text=r[2], metadata=json.loads(r[3])) for r in rows
        ]

    def get_chunk_map(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.list_chunks()}

    def save_log(self, payload: dict[str, Any]) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO experiment_logs(
                    id, ts, query, retrieval_mode, top_k, rerank_enabled, answer_mode,
                    llm_provider, llm_model, embedding_provider, vector_store_provider,
                    retrieved_chunks, answer, latency_ms, retrieval_latency_ms,
                    generation_latency_ms, evaluation_metrics, config_snapshot
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["id"],
                    payload["ts"],
                    payload["query"],
                    payload["retrieval_mode"],
                    payload["top_k"],
                    int(payload["rerank_enabled"]),
                    payload["answer_mode"],
                    payload["llm_provider"],
                    payload["llm_model"],
                    payload["embedding_provider"],
                    payload["vector_store_provider"],
                    json.dumps(payload["retrieved_chunks"], ensure_ascii=False),
                    payload["answer"],
                    payload["latency_ms"],
                    payload["retrieval_latency_ms"],
                    payload["generation_latency_ms"],
                    json.dumps(payload.get("evaluation_metrics", {}), ensure_ascii=False),
                    json.dumps(payload["config_snapshot"], ensure_ascii=False),
                ),
            )
            con.commit()

    def list_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM experiment_logs ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
            columns = [c[1] for c in con.execute("PRAGMA table_info(experiment_logs)").fetchall()]
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(zip(columns, row))
            item["retrieved_chunks"] = json.loads(item["retrieved_chunks"])
            item["evaluation_metrics"] = json.loads(item.get("evaluation_metrics") or "{}")
            item["config_snapshot"] = json.loads(item["config_snapshot"])
            out.append(item)
        return out

    def clear_logs(self) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM experiment_logs")
            con.commit()

    def delete_logs_by_ids(self, ids: list[str]) -> int:
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as con:
            cur = con.execute(f"DELETE FROM experiment_logs WHERE id IN ({placeholders})", ids)
            con.commit()
            return int(cur.rowcount)


def retrieval_items_to_json(items: list[RetrievalItem]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": i.chunk_id,
            "document_id": i.document_id,
            "score": i.score,
            "text": i.text,
            "metadata": i.metadata,
        }
        for i in items
    ]
