## docs/tasks.md

# Tasks

## 実装タスク一覧

| Priority | Task | 内容 | Done条件 |
|---|---|---|---|
| P0 | Project skeleton | ディレクトリ/設定/依存構築 | `streamlit run` が起動 |
| P0 | Provider interfaces | 4 Provider 抽象クラス定義 | 実装が抽象経由で呼ばれる |
| P0 | Ingestion pipeline | txt/pdf/csv/json ingest + chunking | chunks が SQLite + index 化 |
| P0 | BM25 retrieval | rank-bm25 検索実装 | topK 取得可能 |
| P0 | Vector retrieval | e5 embedding + FAISS 実装 | topK 取得可能 |
| P0 | Hybrid retrieval | sparse + dense スコア融合 | 重み調整可能 |
| P0 | Answer generation | ollama 呼び出し + answer mode | 4モード応答 |
| P0 | Logging | experiment logs 保存/表示 | UIで一覧比較可能 |
| P1 | Metadata filter | source/type/tag による絞り込み | filter UI + 検索適用 |
| P1 | Rerank toggle | rerank ON/OFF | 取得順の差を確認可能 |
| P1 | Recall observation | 疑似GTベースで recall@k | ログに指標保存 |
| P2 | Provider expansion | OpenAI/Azure/Chroma/Qdrant | config差し替えで動作 |
| P2 | Eval automation | バッチ実験 runner | CSV/JSON レポート出力 |

## MVPスコープ

### In

- Streamlit 単体で完結
- Local-first（Ollama/FAISS/SQLite）
- 主要比較軸を UI から操作
- 実験ログ永続化

### Out（次フェーズ）

- 認証/マルチユーザー
- 分散処理
- 本番監視基盤（Prometheus/Grafana）

## 実装順（推奨）

1. Domain / Interface 定義
2. SQLite repository
3. Chunking service
4. BM25 + FAISS retrieval
5. Ollama answer generation
6. Streamlit 4画面
7. Experiment logging
8. Recall 指標追加

## 今後の拡張案

- Query rewrite / HyDE / decomposition
- Parent-child retrieval
- Knowledge graph 併用
- Multi-vector indexing
- Prompt template AB test

