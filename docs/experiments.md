## docs/experiments.md

# Experiment Design

## 検証観点一覧

| Category | 観点 | 例 |
|---|---|---|
| Chunking | 分割戦略差 | fixed vs semantic vs heading |
| Chunking | 粒度差 | size=256/512/1024 |
| Chunking | overlap効果 | 0/50/100 |
| Retrieval | 検索方式差 | bm25/vector/hybrid |
| Retrieval | rerank効果 | ON/OFF |
| Retrieval | metadata filter | doc_type=faq のみ |
| Model | LLM差 | qwen2.5 vs gpt系 |
| Model | Embedding差 | e5-small vs OpenAI |
| Infra | VectorDB差 | FAISS vs Chroma vs Qdrant |
| Answer | 回答モード差 | extractive/summarize/unknown/clarify |

## 比較対象の設定軸

```yaml
query_set:
  - q001
  - q002
chunk:
  strategy: [fixed, semantic, heading]
  size: [256, 512]
  overlap: [0, 50]
retrieval:
  mode: [bm25, vector, hybrid]
  top_k: [3, 5, 10]
  rerank: [true, false]
model:
  llm_provider: [ollama]
  llm_model: [qwen2.5]
  embedding_provider: [e5_local]
answer_mode: [extractive, summary, unknown, clarify]
```

## 評価指標

### Retrieval

- `latency_retrieval_ms`
- `top_k`
- `retrieved_scores`
- `recall_at_k`（可能な範囲でGTセット運用）
- `mrr`（将来）

### Answer

- `latency_generation_ms`
- `answer_mode`
- `answer_length`
- `groundedness_proxy`（引用chunk一致率）

### System

- `end_to_end_latency_ms`
- `config_hash`
- `provider_signature`

## 実験ログ項目（SQLite）

| Field | Type | Description |
|---|---|---|
| id | TEXT | UUID |
| ts | TEXT | ISO8601 |
| query | TEXT | 入力クエリ |
| retrieval_mode | TEXT | bm25/vector/hybrid |
| top_k | INTEGER | 取得件数 |
| rerank_enabled | INTEGER | 0/1 |
| answer_mode | TEXT | extractive 等 |
| llm_provider | TEXT | ollama など |
| llm_model | TEXT | qwen2.5 など |
| embedding_provider | TEXT | e5_local など |
| vector_store_provider | TEXT | faiss など |
| retrieved_chunks | TEXT(JSON) | chunk id / score / text |
| answer | TEXT | 最終回答 |
| latency_ms | REAL | E2E latency |
| retrieval_latency_ms | REAL | retrieval latency |
| generation_latency_ms | REAL | generation latency |
| config_snapshot | TEXT(JSON) | 実験時設定 |

## 実験運用ルール（推奨）

- 1回の変更につき1軸のみ変更（A/B 比較）
- queryセットは固定（毎回同一）
- ログをCSV出力し、可視化ノートブックで比較
- 失敗ケース（unknown/clarify）も必ず記録

