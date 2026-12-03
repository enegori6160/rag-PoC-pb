from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Allow running from either repo root or `app/` directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.services.answer_service import AnswerService
from app.core.services.chunking_service import ChunkingService
from app.core.services.config_service import ConfigService
from app.core.services.document_service import DocumentService
from app.core.services.experiment_agent import ExperimentAgentService
from app.core.services.evaluation_service import EvaluationService
from app.core.services.experiment_service import ExperimentService
from app.core.services.provider_factory import ProviderFactory
from app.core.services.retrieval_metrics import compute_retrieval_metrics
from app.core.services.retrieval_service import RetrievalService
from app.infrastructure.search.bm25_retriever import BM25Retriever
from app.infrastructure.storage.sqlite_repo import SQLiteRepository
from app.ui.state import AppServices


def _parse_doc_ids_param(raw_value: Any) -> list[str]:
    values: list[str] = []
    if raw_value is None:
        return values
    if isinstance(raw_value, (list, tuple)):
        for v in raw_value:
            values.extend(_parse_doc_ids_param(v))
        return values

    text = str(raw_value).strip()
    if not text:
        return values
    values.extend(part.strip() for part in text.split(",") if part.strip())
    return values


def _get_gold_doc_ids_from_query_params() -> list[str]:
    qp = st.query_params
    gold_ids = _parse_doc_ids_param(qp.get("gold_doc_ids"))
    expected_ids = _parse_doc_ids_param(qp.get("expected_doc_ids"))
    ids = gold_ids if gold_ids else expected_ids
    return list(dict.fromkeys(ids))


def _render_retrieval_metrics(retrieved_doc_ids: list[str], gold_doc_ids: list[str]) -> None:
    m = compute_retrieval_metrics(retrieved_doc_ids, gold_doc_ids)
    st.markdown(
        f"**Recall@{m.k}: {m.recall_at_k * 100:.1f}% ({m.hit_count}/{m.gold_count})**"
        f"　|　**MRR: {m.mrr:.3f}**　|　**nDCG@{m.k}: {m.ndcg_at_k:.3f}**"
    )
    st.caption(
        "Recall@k=正解文書を上位k件でどれだけ拾えたか / "
        "MRR=最初の正解が何位か（1位=1.0、2位=0.5） / "
        "nDCG@k=正解が上位に集まっているほど1.0に近い"
    )


def _delete_logs_by_ids_compat(repo: Any, ids: list[str]) -> int:
    if not ids:
        return 0
    if hasattr(repo, "delete_logs_by_ids"):
        return int(repo.delete_logs_by_ids(ids))
    placeholders = ",".join("?" for _ in ids)
    with repo._connect() as con:
        cur = con.execute(f"DELETE FROM experiment_logs WHERE id IN ({placeholders})", ids)
        con.commit()
        return int(cur.rowcount)


def _clear_logs_compat(repo: Any) -> None:
    if hasattr(repo, "clear_logs"):
        repo.clear_logs()
        return
    with repo._connect() as con:
        con.execute("DELETE FROM experiment_logs")
        con.commit()


@st.cache_resource
def bootstrap() -> AppServices:
    config = ConfigService("config.yaml").load()
    repo = SQLiteRepository(config["app"]["sqlite_path"])

    llm = ProviderFactory.create_llm(config["providers"]["llm"])
    emb = ProviderFactory.create_embedding(config["providers"]["embedding"])
    vec = ProviderFactory.create_vector_store(config["providers"]["vector_store"], config["app"]["index_dir"])
    rerank = ProviderFactory.create_reranker(config["providers"]["reranker"])

    bm25 = BM25Retriever()
    chunking = ChunkingService()
    doc_service = DocumentService(chunking)
    retrieval = RetrievalService(repo, emb, vec, rerank, bm25, llm_provider=llm)
    retrieval.rebuild_indexes()
    answer = AnswerService(llm)
    evaluator = EvaluationService(emb)
    exp = ExperimentService(
        retrieval,
        answer,
        evaluator,
        repo,
        provider_signature={
            "llm_provider": config["providers"]["llm"]["provider"],
            "llm_model": config["providers"]["llm"]["model"],
            "embedding_provider": config["providers"]["embedding"]["provider"],
            "vector_store_provider": config["providers"]["vector_store"]["provider"],
        },
    )
    agent = ExperimentAgentService(
        retrieval,
        answer,
        evaluator,
        repo,
        provider_signature={
            "llm_provider": config["providers"]["llm"]["provider"],
            "llm_model": config["providers"]["llm"]["model"],
            "embedding_provider": config["providers"]["embedding"]["provider"],
            "vector_store_provider": config["providers"]["vector_store"]["provider"],
        },
    )
    return AppServices(doc_service, retrieval, answer, exp, agent, config)


def documents_tab(sv: AppServices) -> None:
    st.subheader("1. 文書投入")

    chunk_strategy_options = {
        "固定長": "fixed",
        "意味単位": "semantic",
        "構造化（見出し）": "heading",
        "Q&A単位（追加分割なし）": "qa",
        "分割なし（1文書=1チャンク）": "none",
    }
    chunk_strategy_label = st.selectbox("チャンク戦略", list(chunk_strategy_options.keys()), index=0)
    chunk_strategy = chunk_strategy_options[chunk_strategy_label]
    disable_size_overlap = chunk_strategy in {"qa", "none"}
    chunk_size = st.number_input(
        "チャンクサイズ",
        min_value=100,
        max_value=2000,
        value=400,
        step=50,
        disabled=disable_size_overlap,
    )
    overlap = st.number_input(
        "オーバーラップ",
        min_value=0,
        max_value=500,
        value=50,
        step=10,
        disabled=disable_size_overlap,
    )

    uploaded = st.file_uploader("ファイルをアップロード", accept_multiple_files=True, type=["txt", "md", "pdf", "csv", "json"])
    use_samples = st.checkbox("サンプルDBデータを読み込む", value=True)

    if st.button("インデックス構築", type="primary"):
        started = time.perf_counter()
        chunks = []
        warnings: list[str] = []
        parsed_docs = 0
        parse_ms = 0.0
        chunking_ms = 0.0
        if uploaded:
            for f in uploaded:
                parse_started = time.perf_counter()
                doc_id, text, md = sv.document_service.parse_uploaded_file(f.name, f.read())
                parse_ms += (time.perf_counter() - parse_started) * 1000
                parsed_docs += 1
                if md.get("parse_warning") == "pdf_text_extraction_failed":
                    warnings.append(
                        f"{f.name}: PDFからテキストを抽出できませんでした。スキャンPDFの可能性があります。"
                    )
                chunk_started = time.perf_counter()
                chunks.extend(
                    sv.document_service.build_chunks(doc_id, text, chunk_strategy, int(chunk_size), int(overlap), md)
                )
                chunking_ms += (time.perf_counter() - chunk_started) * 1000

        if use_samples:
            for doc_id, text, md in sv.document_service.load_sample_records():
                parsed_docs += 1
                chunk_started = time.perf_counter()
                chunks.extend(
                    sv.document_service.build_chunks(doc_id, text, chunk_strategy, int(chunk_size), int(overlap), md)
                )
                chunking_ms += (time.perf_counter() - chunk_started) * 1000

        index_started = time.perf_counter()
        sv.experiment_service.repo.clear_chunks()
        sv.experiment_service.repo.save_chunks(chunks)
        sv.retrieval_service.rebuild_indexes()
        index_ms = (time.perf_counter() - index_started) * 1000
        total_ms = (time.perf_counter() - started) * 1000
        avg_chunk_chars = (sum(len(c.text) for c in chunks) / len(chunks)) if chunks else 0.0
        ingest_stats = {
            "parsed_docs": parsed_docs,
            "chunk_count": len(chunks),
            "avg_chunk_chars": round(avg_chunk_chars, 1),
            "parse_ms": round(parse_ms, 2),
            "chunking_ms": round(chunking_ms, 2),
            "index_ms": round(index_ms, 2),
            "total_ms": round(total_ms, 2),
        }
        st.session_state["last_ingest_config"] = {
            "chunk_strategy": chunk_strategy,
            "chunk_strategy_label": chunk_strategy_label,
            "chunk_size": int(chunk_size),
            "overlap": int(overlap),
            "use_samples": use_samples,
            "uploaded_files": [f.name for f in uploaded] if uploaded else [],
            "ingest_stats": ingest_stats,
        }
        st.success(f"{len(chunks)} 件のチャンクをインデックス化しました")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("前処理合計(ms)", f"{ingest_stats['total_ms']:.2f}")
        c2.metric("解析(ms)", f"{ingest_stats['parse_ms']:.2f}")
        c3.metric("チャンク化(ms)", f"{ingest_stats['chunking_ms']:.2f}")
        c4.metric("索引更新(ms)", f"{ingest_stats['index_ms']:.2f}")
        for w in warnings:
            st.warning(w)


def search_tab(sv: AppServices) -> None:
    st.subheader("2. 検索実験")
    gold_doc_ids = _get_gold_doc_ids_from_query_params()

    query = st.text_input("クエリ", value="RAGの検索品質を改善するには？")
    mode_options = {"BM25": "bm25", "ベクトル": "vector", "ハイブリッド": "hybrid"}
    mode_label = st.selectbox("検索モード", list(mode_options.keys()), index=2)
    mode = mode_options[mode_label]
    top_k = st.slider("上位取得件数 (TopK)", min_value=1, max_value=20, value=5)
    rerank = st.toggle("リランキング", value=False)
    use_hyde = st.toggle("HyDE（仮想ドキュメント埋め込み）", value=False, help="クエリの代わりにLLMが生成した仮の回答文を埋め込んで検索します。ベクトル・ハイブリッドモード時のみ有効。")
    hyde_weight = 1.0
    if use_hyde:
        hyde_weight = st.slider(
            "HyDEの重み",
            0.0, 1.0, 1.0,
            help="1.0=仮の回答文のみで検索（従来動作）。下げるほど元のクエリの埋め込みを混ぜるため、仮の回答文が質問の意図から外れた場合の悪影響を抑えられます。目安は0.5前後。",
        )
    answer_mode_options = {"抜粋": "extractive", "要約": "summary", "不明": "unknown", "確認質問": "clarify"}
    answer_mode_label = st.selectbox("回答モード", list(answer_mode_options.keys()), index=0)
    answer_mode = answer_mode_options[answer_mode_label]
    hybrid_alpha = st.slider("ハイブリッド係数 (BM25の重み)", 0.0, 1.0, 0.5)
    min_score_ratio = st.slider(
        "低スコア文書の除外閾値（1位スコア比）",
        0.0, 1.0, 0.0,
        help="検索1位のスコアに対してこの割合未満の文書を回答の材料から除外します。0=無効（全件使用、従来動作）。無関係な文脈が回答に混ざるのを防ぎます。",
    )
    agent_mode = st.toggle("Agent Mode（自動最適化）", value=False, help="ONにすると複数の検索設定を自動試行し、最良結果を選択します。")

    with st.expander("メタデータフィルタ"):
        key = st.text_input("キー", value="")
        value = st.text_input("値", value="")

    if st.button("実験を実行", type="primary"):
        metadata_filter: dict[str, Any] | None = None
        if key and value:
            metadata_filter = {key: value}

        snapshot = {
            "retrieval_mode": mode,
            "top_k": top_k,
            "rerank": rerank,
            "use_hyde": use_hyde,
            "hyde_weight": hyde_weight,
            "min_score_ratio": min_score_ratio,
            "agent_mode": agent_mode,
            "answer_mode": answer_mode,
            "hybrid_alpha": hybrid_alpha,
            "metadata_filter": metadata_filter,
            "ingest": st.session_state.get("last_ingest_config", {}),
        }
        if agent_mode:
            result = sv.experiment_agent_service.run(
                query=query,
                answer_mode=answer_mode,
                metadata_filter=metadata_filter,
                base_config_snapshot=snapshot,
            )
        else:
            result = sv.experiment_service.run(
                query=query,
                retrieval_mode=mode,
                top_k=top_k,
                metadata_filter=metadata_filter,
                rerank=rerank,
                answer_mode=answer_mode,
                config_snapshot=snapshot,
                hybrid_alpha=hybrid_alpha,
                use_hyde=use_hyde,
                hyde_weight=hyde_weight,
                min_score_ratio=min_score_ratio if min_score_ratio > 0 else None,
            )
        st.session_state["last_result"] = result
        st.success("実験が完了しました")

    render_result_panel(gold_doc_ids=gold_doc_ids)
    render_recent_performance_table(sv)


def render_result_panel(gold_doc_ids: list[str]) -> None:
    st.markdown("### 実験結果")
    result = st.session_state.get("last_result")
    if not result:
        st.info("先に実験を実行してください")
        return

    if isinstance(result, dict) and result.get("best_trial"):
        _render_agent_result_panel(result, gold_doc_ids)
        return

    if result.retrieval.hyde_query is not None:
        with st.expander("HyDE: 変換後クエリ（仮想ドキュメント）", expanded=True):
            st.caption("元のクエリ")
            st.write(result.query)
            st.caption("LLMが生成した仮の回答文（これを埋め込んで検索）")
            st.write(result.retrieval.hyde_query)

    st.markdown(f"**回答 ({result.answer_mode})**")
    st.write(result.answer)

    c1, c2, c3 = st.columns(3)
    c1.metric("検索工程(ms)", f"{result.retrieval.latency_ms:.2f}")
    c2.metric("回答生成工程(ms)", f"{result.generation_latency_ms:.2f}")
    c3.metric("実験合計(ms)", f"{result.total_latency_ms:.2f}")

    ingest_stats = result.config_snapshot.get("ingest", {}).get("ingest_stats", {})
    if ingest_stats:
        st.markdown("#### 前処理工程（直近インデックス構築）")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("前処理合計(ms)", f"{float(ingest_stats.get('total_ms', 0.0)):.2f}")
        p2.metric("解析(ms)", f"{float(ingest_stats.get('parse_ms', 0.0)):.2f}")
        p3.metric("チャンク化(ms)", f"{float(ingest_stats.get('chunking_ms', 0.0)):.2f}")
        p4.metric("索引更新(ms)", f"{float(ingest_stats.get('index_ms', 0.0)):.2f}")
        st.caption(
            f"文書数: {ingest_stats.get('parsed_docs', 0)} / "
            f"チャンク数: {ingest_stats.get('chunk_count', 0)} / "
            f"平均文字数: {ingest_stats.get('avg_chunk_chars', 0)}"
        )

    metrics = result.evaluation_metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Answer Relevancy", f"{metrics.get('answer_relevancy', 0.0):.3f}")
    m2.metric("Faithfulness", f"{metrics.get('faithfulness', 0.0):.3f}")
    m3.metric("Context Recall", f"{metrics.get('context_recall', 0.0):.3f}")
    m4.metric("Context Precision", f"{metrics.get('context_precision', 0.0):.3f}")

    with st.expander("評価メトリクスの見方"):
        st.markdown(
            "**各指標の意味と、スコアが低いときに疑うポイント**\n\n"
            "- `Answer Relevancy`: 生成回答が質問意図にどれだけ整合しているかを評価する指標。"
            "つまり「質問に対してちゃんと答えているか」。\n"
            "  - 低い場合に疑う原因: **質問が曖昧・広すぎる** / プロンプトの指示が不十分で回答が脱線している / 検索結果に引きずられて論点がズレている\n"
            "  - まず試すこと: 質問を具体的に書き直す → 改善しなければシステムプロンプトを見直す\n\n"
            "- `Faithfulness`: 回答内の主張がコンテキストで裏付けられているかを評価する指標。"
            "つまり「でっち上げや嘘が混ざっていないか」。\n"
            "  - 低い場合に疑う原因: **検索で拾ったチャンクに根拠が足りない**のにLLMが補完して答えている / チャンクサイズが小さすぎて文脈が切れている / temperature が高すぎる\n"
            "  - まず試すこと: top_k を増やす or チャンクサイズを大きくする → 改善しなければプロンプトで「根拠がない場合は答えないで」と指示する\n\n"
            "- `Context Recall`: 答えに必要な情報を検索がどれだけ拾えているかを示す指標。"
            "つまり「答えに必要な情報を取りこぼしていないか」。\n"
            "  - 低い場合に疑う原因: **元データにそもそも情報がない** / チャンク分割で関連箇所が別チャンクに分断されている / 埋め込みモデルと質問文の相性が悪い\n"
            "  - まず試すこと: 該当トピックが元データに存在するか確認 → あるならチャンクサイズ・オーバーラップを調整 → それでもダメなら検索モードを変える（BM25↔ベクトル↔ハイブリッド）\n\n"
            "- `Context Precision`: 取得したコンテキストのうち、実際に有用な情報の割合を示す指標。"
            "つまり「関係ない情報まで拾いすぎていないか」。\n"
            "  - 低い場合に疑う原因: **top_k が大きすぎてノイズが多い** / チャンクサイズが大きすぎて無関係な内容が混入している / 質問のキーワードが汎用的すぎる\n"
            "  - まず試すこと: top_k を減らす → 改善しなければチャンクサイズを小さくする → 質問文をより具体的にする\n\n"
            "**目安レンジ（0.0〜1.0）**\n"
            "- `Answer Relevancy`: 0.40未満=悪い / 0.40〜0.70=まあまあ / 0.70以上=良い\n"
            "- `Faithfulness`: 0.50未満=悪い / 0.50〜0.80=まあまあ / 0.80以上=良い\n"
            "- `Context Recall`: 0.40未満=悪い / 0.40〜0.70=まあまあ / 0.70以上=良い\n"
            "- `Context Precision`: 0.40未満=悪い / 0.40〜0.70=まあまあ / 0.70以上=良い\n\n"
            "※このアプリではヒューリスティック評価を使っているため、絶対値よりも比較（設定変更前後の差分）で見るのがおすすめです。"
        )

    with st.expander("検索結果テーブルのスコアの見方"):
        st.markdown(
            "**スコアの読み方**\n\n"
            "- `スコア` は検索モードごとに意味が異なります（`BM25` / `ベクトル` / `ハイブリッド` で別物）。モードをまたいで数値をそのまま比較しないでください。\n"
            "- `ベクトル`（内積スコア）: 高いほど関連性が高い。目安は 0.30未満=弱い / 0.30〜0.55=まあまあ / 0.55以上=強い。\n"
            "- `ハイブリッド`: BM25とベクトルを正規化して合成したスコアで、概ね 0.0〜1.0。目安は 0.35未満=弱い / 0.35〜0.65=まあまあ / 0.65以上=強い。\n"
            "- `BM25`: コーパスサイズや語分布で値が変わるため絶対値の相場は固定できません。上位同士の差分で見てください（1位だけ飛び抜けていれば、質問の意図に刺さっている可能性が高い）。\n\n"
            "**上位スコアが低い・差がないときに疑うポイント**\n\n"
            "- 上位チャンクのスコアが全体的に低い\n"
            "  - 疑う原因: **元データに該当トピックの情報が不足している** / 質問文と文書の語彙・表現がかみ合っていない / 埋め込みモデルとドメインの相性が悪い\n"
            "  - まず試すこと: 元データに情報があるか目視確認 → あるなら質問の言い回しを文書寄りに変えてみる → 検索モードを切り替える（特にBM25は専門用語の完全一致に強い）\n\n"
            "- 上位チャンク間でスコアの差がほとんどない（横並び）\n"
            "  - 疑う原因: **質問が抽象的すぎて検索が絞り込めていない** / チャンクサイズが小さすぎて似たような断片が大量にヒットしている\n"
            "  - まず試すこと: 質問にキーワードや条件を足して具体化する → 改善しなければチャンクサイズを大きくする\n\n"
            "- 上位チャンクの中身を見ると関係ない内容が混ざっている\n"
            "  - 疑う原因: **top_k が大きすぎる** / チャンクサイズが大きすぎて無関係な文脈を巻き込んでいる / ハイブリッドのBM25側がノイズを引き上げている\n"
            "  - まず試すこと: top_k を減らす → チャンクサイズを小さくする → ハイブリッドの重み配分を調整するか、ベクトル単体に切り替えてみる\n\n"
            "※実運用では絶対値より、同じ質問で設定を変えたときに `上位チャンクの顔ぶれ` と `評価メトリクス` が改善したかで判断するのがおすすめです。"
        )

    if gold_doc_ids:
        retrieved_doc_ids = [item.document_id for item in result.retrieval.items if item.document_id]
        _render_retrieval_metrics(retrieved_doc_ids, gold_doc_ids)

    table = [
        {
            "順位": i + 1,
            "ドキュメントID": item.document_id,
            "チャンクID": item.chunk_id,
            "スコア": round(item.score, 5),
            "メタデータ": json.dumps(item.metadata, ensure_ascii=False),
            "本文": item.text[:500],
        }
        for i, item in enumerate(result.retrieval.items)
    ]
    st.dataframe(pd.DataFrame(table), use_container_width=True)


def _render_agent_result_panel(result: dict[str, Any], gold_doc_ids: list[str]) -> None:
    st.markdown("**回答 (agent)**")
    st.write(result["answer"])
    st.caption(result.get("reasoning", ""))

    c1, c2, c3 = st.columns(3)
    c1.metric("検索工程(ms)", f"{float(result.get('retrieval_latency_ms', 0.0)):.2f}")
    c2.metric("回答生成工程(ms)", f"{float(result.get('generation_latency_ms', 0.0)):.2f}")
    c3.metric("実験合計(ms)", f"{float(result.get('total_latency_ms', 0.0)):.2f}")

    metrics = result.get("evaluation_metrics", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avg Retrieval", f"{float(metrics.get('avg_retrieval_score', 0.0)):.3f}")
    m2.metric("Diversity Bonus", f"{float(metrics.get('diversity_bonus', 0.0)):.3f}")
    m3.metric("Answer Confidence", f"{float(metrics.get('answer_confidence', 0.0)):.3f}")
    m4.metric("Composite", f"{float(metrics.get('composite_score', 0.0)):.3f}")

    best_trial = result["best_trial"]
    retrieved_chunks = best_trial.get("retrieved_chunks", [])
    if gold_doc_ids:
        retrieved_doc_ids = [str(item.get("document_id", "")) for item in retrieved_chunks if item.get("document_id")]
        _render_retrieval_metrics(retrieved_doc_ids, gold_doc_ids)

    with st.expander("Agent Trial Summary", expanded=True):
        trial_rows = []
        for trial in result.get("trials", []):
            trial_rows.append(
                {
                    "iteration": trial["iteration"],
                    "mode": trial["retrieval_mode"],
                    "top_k": trial["top_k"],
                    "rerank": trial["rerank"],
                    "hyde": trial["use_hyde"],
                    "avg_retrieval_score": trial["metrics"]["avg_retrieval_score"],
                    "diversity_bonus": trial["metrics"]["diversity_bonus"],
                    "answer_confidence": trial["metrics"]["answer_confidence"],
                    "composite_score": trial["metrics"]["composite_score"],
                }
            )
        st.dataframe(pd.DataFrame(trial_rows), use_container_width=True)

    table = [
        {
            "順位": i + 1,
            "ドキュメントID": item.get("document_id"),
            "チャンクID": item.get("chunk_id"),
            "スコア": round(float(item.get("score", 0.0)), 5),
            "メタデータ": json.dumps(item.get("metadata", {}), ensure_ascii=False),
            "本文": str(item.get("text", ""))[:500],
        }
        for i, item in enumerate(retrieved_chunks)
    ]
    st.dataframe(pd.DataFrame(table), use_container_width=True)


def render_recent_performance_table(sv: AppServices) -> None:
    st.markdown("### 直近の性能比較")
    logs = sv.experiment_service.repo.list_logs(limit=30)
    if not logs:
        st.info("比較対象のログがありません")
        return

    rows = []
    for log in logs:
        ingest = log.get("config_snapshot", {}).get("ingest", {})
        ingest_stats = ingest.get("ingest_stats", {})
        eval_metrics = log.get("evaluation_metrics", {})
        rows.append(
            {
                "時刻": log["ts"],
                "チャンク方式": ingest.get("chunk_strategy_label", "-"),
                "前処理合計(ms)": round(float(ingest_stats.get("total_ms", 0.0)), 2),
                "検索モード": log["retrieval_mode"],
                "HyDE": bool(log.get("config_snapshot", {}).get("use_hyde", False)),
                "TopK": log["top_k"],
                "リランキング": bool(log["rerank_enabled"]),
                "Answer Relevancy": round(float(eval_metrics.get("answer_relevancy", 0.0)), 3),
                "Faithfulness": round(float(eval_metrics.get("faithfulness", 0.0)), 3),
                "Context Recall": round(float(eval_metrics.get("context_recall", 0.0)), 3),
                "Context Precision": round(float(eval_metrics.get("context_precision", 0.0)), 3),
                "検索レイテンシ(ms)": round(log["retrieval_latency_ms"], 2),
                "生成レイテンシ(ms)": round(log["generation_latency_ms"], 2),
                "合計レイテンシ(ms)": round(log["latency_ms"], 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def logs_tab(sv: AppServices) -> None:
    st.subheader("3. 実験ログ")
    limit = st.slider("ログ表示件数", min_value=10, max_value=500, value=100, step=10)
    logs = sv.experiment_service.repo.list_logs(limit=limit)
    if not logs:
        st.info("ログはまだありません")
        return

    rows = []
    for log in logs:
        ingest = log.get("config_snapshot", {}).get("ingest", {})
        ingest_stats = ingest.get("ingest_stats", {})
        eval_metrics = log.get("evaluation_metrics", {})
        rows.append(
            {
                "削除": False,
                "ログID": log["id"],
                "時刻": log["ts"],
                "クエリ": log["query"],
                "チャンク方式": ingest.get("chunk_strategy_label", "-"),
                "前処理合計(ms)": round(float(ingest_stats.get("total_ms", 0.0)), 2),
                "検索モード": log["retrieval_mode"],
                "HyDE": bool(log.get("config_snapshot", {}).get("use_hyde", False)),
                "TopK": log["top_k"],
                "リランキング": log["rerank_enabled"],
                "回答モード": log["answer_mode"],
                "LLMモデル": log["llm_model"],
                "Answer Relevancy": round(float(eval_metrics.get("answer_relevancy", 0.0)), 3),
                "Faithfulness": round(float(eval_metrics.get("faithfulness", 0.0)), 3),
                "Context Recall": round(float(eval_metrics.get("context_recall", 0.0)), 3),
                "Context Precision": round(float(eval_metrics.get("context_precision", 0.0)), 3),
                "合計レイテンシ(ms)": round(log["latency_ms"], 2),
                "検索レイテンシ(ms)": round(log["retrieval_latency_ms"], 2),
                "生成レイテンシ(ms)": round(log["generation_latency_ms"], 2),
            }
        )
    logs_df = pd.DataFrame(rows)
    edited_df = st.data_editor(
        logs_df,
        use_container_width=True,
        hide_index=True,
        disabled=[c for c in logs_df.columns if c != "削除"],
        column_config={
            "削除": st.column_config.CheckboxColumn("削除", help="削除対象にするレコードを選択"),
            "ログID": st.column_config.TextColumn("ログID", disabled=True, width="medium"),
        },
        key="logs_editor",
    )

    st.markdown("#### ログ削除")
    selected_ids = edited_df.loc[edited_df["削除"] == True, "ログID"].tolist()
    confirm_selected = st.checkbox("選択レコードを削除してよい", value=False, key="confirm_delete_selected")
    if st.button("選択レコードを削除"):
        if not selected_ids:
            st.warning("削除対象レコードを選択してください")
        elif not confirm_selected:
            st.warning("確認チェックをオンにしてください")
        else:
            deleted = _delete_logs_by_ids_compat(sv.experiment_service.repo, selected_ids)
            st.success(f"{deleted} 件のログを削除しました")
            st.rerun()

    st.markdown("---")
    confirm_all = st.checkbox("全ログを削除してよい", value=False, key="confirm_delete_all")
    if st.button("全ログを削除", type="secondary"):
        if not confirm_all:
            st.warning("確認チェックをオンにしてください")
        else:
            _clear_logs_compat(sv.experiment_service.repo)
            st.success("全ログを削除しました")
            st.rerun()

    with st.expander("生ログ JSON"):
        st.json(logs[0])


def main() -> None:
    services = bootstrap()
    st.set_page_config(page_title=services.config["app"]["title"], layout="wide")
    st.title(services.config["app"]["title"])

    tab1, tab2, tab3 = st.tabs(["文書投入", "検索実験", "実験ログ"])
    with tab1:
        documents_tab(services)
    with tab2:
        search_tab(services)
    with tab3:
        logs_tab(services)


if __name__ == "__main__":
    main()
