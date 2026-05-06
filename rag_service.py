from typing import Any, AsyncGenerator

from llm_client import LLMClient
from milvus_client import MilvusFinanceClient


class RAGService:
    def __init__(self, llm_client: LLMClient, milvus_client: MilvusFinanceClient) -> None:
        self.llm_client = llm_client
        self.milvus_client = milvus_client

    def retrieve(self, question: str, company_id: int, year: int | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        return self.milvus_client.search_chunks(
            question=question,
            company_id=company_id,
            year=year,
            top_k=top_k,
        )

    def _build_messages(self, question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
        context = "\n\n".join([f"[片段{i + 1}] {item['text']}" for i, item in enumerate(chunks)])

        system_prompt = (
            "你是企业投融资课程助教。"
            "请严格依据给定财报片段回答问题；"
            "如果片段无法支持结论，请明确说明信息不足，不要编造。"
        )

        user_prompt = (
            f"已检索到的财报片段：\n{context}\n\n"
            f"用户问题：{question}\n"
            "请给出结构清晰的中文回答。"
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    async def chat_stream(
        self,
        question: str,
        company_id: int,
        year: int | None = None,
        top_k: int = 3,
    ) -> AsyncGenerator[dict[str, Any], None]:
        chunks = self.retrieve(question=question, company_id=company_id, year=year, top_k=top_k)
        sources = [item["text"] for item in chunks]
        yield {"type": "sources", "data": sources}

        messages = self._build_messages(question=question, chunks=chunks)
        async for token in self.llm_client.stream_chat(messages=messages):
            yield {"type": "token", "data": token}

        yield {"type": "done", "data": ""}
