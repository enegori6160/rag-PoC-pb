# RAG Retrieval Workbench (PoC)

RAG を「チャットアプリとして使う」のではなく、**検索品質・設計差分・モデル差分を比較検証するための実験基盤**として構築する PoC です。

## 目的

このプロジェクトの主目的は以下です。

- Chunk 分割戦略の比較（fixed / semantic / heading / overlap）
- 検索方式の比較（BM25 / Vector / Hybrid / Metadata Filter / Rerank）
- モデル・基盤の差し替え比較（LLM / Embedding / VectorStore）
- 回答モード比較（抜粋 / 要約 / 不明 / 確認質問）
- 実験ログの定量比較（latency / score / topK / recall）

## 技術構成（MVP）

| Layer | Tech |
|---|---|
| Frontend | Streamlit |
| Backend | Python (FastAPI optional) |
| Storage | SQLite |
| Sparse Search | rank-bm25 |
| Dense Search | FAISS |
| Embedding | `intfloat/multilingual-e5-small` |
| LLM | Ollama (`qwen2.5`) |

## 設計方針

- Provider 分離（抽象 + 実装）
  - `LLMProvider`
  - `EmbeddingProvider`
  - `VectorStoreProvider`
  - `RerankerProvider`
- Clean Architecture 寄り
- Service 層分離
- `config.yaml` による差し替え
- 型ヒント徹底
- 機能追加に強い構成

## MVP機能

### 1) 文書投入

- txt / pdf / csv / faq json / db sample data
- Chunk 設定（size / overlap / strategy）
- インデックス再構築

### 2) 検索実験

- query 入力
- 検索方式切替（bm25 / vector / hybrid）
- topK 切替
- chunk 設定切替
- metadata filter
- rerank ON/OFF
- llm 切替（provider + model）

### 3) 結果比較

- retrieved chunks 一覧
- score / metadata / chunk content
- 最終回答
- latency

### 4) 実験ログ

- provider / model / query / topK
- retrieved chunks
- answer
- latency
- config snapshot

## ディレクトリ構成

```text
.
├── app/
│   ├── core/
│   │   ├── domain/
│   │   ├── providers/
│   │   └── services/
│   ├── infrastructure/
│   │   ├── providers/
│   │   ├── search/
│   │   └── storage/
│   ├── ui/
│   └── main.py
├── data/
├── docs/
├── samples/
├── config.yaml
├── requirements.txt
└── README.md
```

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### Ollama モデル準備

```bash
ollama pull qwen2.5
```

### 環境変数（任意）

`config.yaml` は `${VAR_NAME:-default}` 形式で環境変数を参照できます。ローカル設定を変えたい場合は `.env.example` を `.env` にコピーして値を編集してください（`.env` は gitignore 対象）。

```bash
cp .env.example .env
```

将来 OpenAI / Azure OpenAI 等の provider を追加する際は、APIキーを `config.yaml` に直書きせず `.env` 経由の環境変数で渡してください。

## 実行

```bash
streamlit run app/main.py
```

## 使い方（最短）

1. `Documents` タブでサンプルデータを投入
2. Chunk 設定を調整して `Build Index`
3. `Search` タブで query を入力し、検索方式を切替
4. `Results` で retrieved chunks と回答を比較
5. `Experiment Logs` で実験結果を蓄積・比較

## 今後の拡張

- OpenAI / Azure OpenAI provider 追加
- Chroma / Qdrant vector store 追加
- Cross-Encoder reranker（`bge-reranker` 等）
- 評価セット駆動の自動ベンチマーク

