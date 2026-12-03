from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    """検索結果の順位を考慮した評価指標。

    - recall_at_k: 正解文書のうち上位k件に含まれた割合（順位は考慮しない）
    - mrr: 最初に正解文書が現れた順位の逆数（1位=1.0、2位=0.5、3位=0.33…）
    - ndcg_at_k: 正解文書が上位に集まっているほど1.0に近づく指標
    - hit_count / gold_count: 上位k件に含まれた正解数 / 正解文書の総数
    - k: 評価対象とした検索結果の件数（重複文書は1件に数える）
    """

    k: int
    hit_count: int
    gold_count: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float


def compute_retrieval_metrics(retrieved_doc_ids: list[str], gold_doc_ids: list[str]) -> RetrievalMetrics:
    """検索結果の文書ID列（順位順）と正解文書IDから各指標を計算する。

    チャンク単位の検索では同じ文書が複数回現れるため、
    最初に登場した順位を採用して文書単位に重複排除してから計算する。
    """
    unique_retrieved = list(dict.fromkeys(retrieved_doc_ids))
    unique_gold = list(dict.fromkeys(gold_doc_ids))
    k = len(unique_retrieved)

    if not unique_gold:
        return RetrievalMetrics(k=k, hit_count=0, gold_count=0, recall_at_k=0.0, mrr=0.0, ndcg_at_k=0.0)

    gold_set = set(unique_gold)
    relevances = [1 if doc_id in gold_set else 0 for doc_id in unique_retrieved]
    hit_count = sum(relevances)

    recall = hit_count / len(unique_gold)
    mrr = _mrr(relevances)
    ndcg = _ndcg(relevances, ideal_hits=min(len(unique_gold), k))

    return RetrievalMetrics(
        k=k,
        hit_count=hit_count,
        gold_count=len(unique_gold),
        recall_at_k=recall,
        mrr=mrr,
        ndcg_at_k=ndcg,
    )


def _mrr(relevances: list[int]) -> float:
    for rank, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def _ndcg(relevances: list[int], ideal_hits: int) -> float:
    if ideal_hits <= 0:
        return 0.0
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg
