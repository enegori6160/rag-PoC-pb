from __future__ import annotations

import ollama

from app.core.domain.models import RetrievalItem
from app.core.providers.base import LLMProvider


class OllamaLLMProvider(LLMProvider):
    def __init__(self, model: str, base_url: str) -> None:
        self.model = model
        self.client = ollama.Client(host=base_url)

    def generate(self, query: str, context_chunks: list[RetrievalItem], mode: str) -> str:
        context = "\n\n".join([f"[{i+1}] {c.text}" for i, c in enumerate(context_chunks)])

        if mode == "hyde":
            prompt = (
                "次の質問に対して、実際のドキュメントに書かれていそうな典型的な回答文を1〜3文で生成してください。"
                "推測で構いません。\n"
                f"# 質問\n{query}\n\n"
                "# 仮の回答\n"
            )
            resp = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp["message"]["content"]

        if mode == "summary":
            instruction = "次のコンテキストを要約して回答してください。"
        elif mode == "unknown":
            instruction = "根拠が弱い場合は『不明』と明示して回答してください。"
        elif mode == "clarify":
            instruction = "情報不足なら確認質問を先に返してください。"
        else:
            instruction = "コンテキストから抜粋ベースで回答してください。"

        prompt = (
            f"{instruction}\n"
            f"# Query\n{query}\n\n"
            f"# Context\n{context}\n\n"
            "# Output\n日本語で簡潔に。"
        )

        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp["message"]["content"]
