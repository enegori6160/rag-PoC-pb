## docs/architecture.md

# Architecture

## システム構成

本 PoC は「UI/設定」と「実験実行エンジン」を分離し、Provider 差し替えで比較可能にします。

```mermaid
flowchart LR
    U[Streamlit UI] --> S[ExperimentService]
    S --> C[ChunkingService]
    S --> R[RetrievalService]
    S --> A[AnswerService]
    S --> L[ExperimentLogRepository]

    C --> EP[EmbeddingProvider]
    R --> VSP[VectorStoreProvider]
    R --> BM[BM25 Index]
    R --> RP[RerankerProvider]
    A --> LP[LLMProvider]

    EP --> ST[sentence-transformers]
    VSP --> FA[FAISS]
    LP --> OL[Ollama]
    L --> SQ[(SQLite)]
```

## レイヤー構成

```mermaid
flowchart TB
    subgraph Presentation
        UI[Streamlit Pages]
    end

    subgraph Application
        ES[ExperimentService]
        DS[DocumentService]
        RS[RetrievalService]
        AS[AnswerService]
        LS[LogService]
    end

    subgraph Domain
        ENT[Entities: Chunk, Query, RetrievalResult, Log]
        INT[Provider Interfaces]
    end

    subgraph Infrastructure
        OLL[OllamaLLMProvider]
        E5[E5EmbeddingProvider]
        FAI[FaissVectorStoreProvider]
        BM25[BM25Retriever]
        SQL[SQLite repositories]
    end

    UI --> ES
    ES --> DS
    ES --> RS
    ES --> AS
    ES --> LS
    DS --> INT
    RS --> INT
    AS --> INT
    INT --> OLL
    INT --> E5
    INT --> FAI
    RS --> BM25
    LS --> SQL
```

## Provider設計

抽象クラスを `app/core/providers/` に定義。

- `LLMProvider`: `generate(prompt, context, mode)`
- `EmbeddingProvider`: `embed_documents(texts)`, `embed_query(query)`
- `VectorStoreProvider`: `upsert(chunks, vectors)`, `search(query_vec, top_k, filter)`
- `RerankerProvider`: `rerank(query, candidates, top_k)`

### 差し替えポリシー

- 本体サービスは抽象に依存
- 実装は `ProviderFactory` が `config.yaml` から生成
- プロトコル互換を守れば新規 provider を追加可能

## データフロー

```mermaid
sequenceDiagram
    participant UI as Streamlit UI
    participant ES as ExperimentService
    participant DS as DocumentService
    participant RS as RetrievalService
    participant AS as AnswerService
    participant DB as SQLite

    UI->>ES: run_experiment(config, query)
    ES->>RS: retrieve(query, config)
    RS-->>ES: chunks + scores + latency
    ES->>AS: answer(query, chunks, answer_mode)
    AS-->>ES: answer + latency
    ES->>DB: save_experiment(log)
    ES-->>UI: full result bundle
```

## 差し替えポイント

| Component | Current MVP | Planned |
|---|---|---|
| LLMProvider | Ollama/qwen2.5 | OpenAI, Azure OpenAI |
| EmbeddingProvider | multilingual-e5-small | OpenAI Embeddings |
| VectorStoreProvider | FAISS | Chroma, Qdrant |
| RerankerProvider | Simple score rerank | Cross-Encoder reranker |

## 設計上の重要判断

- **可観測性優先**: 回答よりも `retrieval artifacts` を可視化
- **再現性優先**: `config snapshot` をログに固定
- **比較容易性優先**: UIから切替可能なパラメータを最初に実装
- **無料中心**: Ollama + local embedding + FAISS + SQLite

