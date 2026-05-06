import json
import os
import uuid
from typing import Any, Callable

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm_client import LLMClient
from milvus_client import MilvusFinanceClient
from rag_service import RAGService
from session_store import InterviewSessionStore


router = APIRouter(prefix="/api/ai", tags=["ai"])

llm_client = LLMClient()
vector_store_dir = os.getenv("VECTOR_STORE_DIR", "./vector_store/chroma")
milvus_client = MilvusFinanceClient(uri=vector_store_dir)
rag_service = RAGService(llm_client=llm_client, milvus_client=milvus_client)
session_db_path = os.getenv("SESSION_DB_PATH", "./vector_store/interview_memory.sqlite3")
interview_store = InterviewSessionStore(db_path=session_db_path)


class ChatRequest(BaseModel):
    question: str
    company_id: int
    year: int | None = None


class ParamSuggestionRequest(BaseModel):
    param_name: str
    company_id: int
    student_input: str | None = None
    industry: str | None = None


class SimulateInterviewRequest(BaseModel):
    context: str
    company_id: int
    role: str = "fund_manager"
    session_id: str | None = None
    history_rounds: int = Field(default=3, ge=1, le=10)


class ReportItem(BaseModel):
    question: str
    student_answer: str
    reference: str
    score_max: float


class ReportPreGradeRequest(BaseModel):
    report_id: int | None = None
    items: list[ReportItem] | None = None


class SummaryRequest(BaseModel):
    company_id: int
    year: int


class FeedbackRequest(BaseModel):
    question_id: str
    helpful: bool


def _to_sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _safe_json_or_default(text: str, default_data: dict[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        return default_data


def _stream_llm_response(
    messages: list[dict[str, str]],
    chunk_builder: Callable[[str], Any] | None = None,
    on_complete: Callable[[str], None] | None = None,
):
    async def event_generator():
        try:
            full_text = ""
            async for token in llm_client.stream_chat(messages=messages):
                full_text += token
                yield _to_sse("token", token)

            if on_complete is not None:
                on_complete(full_text)

            if chunk_builder is not None:
                yield _to_sse("chunk", chunk_builder(full_text))

            yield _to_sse("done", "")
        except Exception as exc:
            yield _to_sse("error", {"message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _format_interview_history(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "无"

    lines: list[str] = []
    for index, turn in enumerate(turns, start=1):
        lines.append(f"第{index}轮-学生：{turn['user_context']}")
        lines.append(f"第{index}轮-追问：{turn['ai_question']}")
    return "\n".join(lines)


@router.post("/chat/")
async def chat(payload: ChatRequest) -> StreamingResponse:
    async def event_generator():
        try:
            async for event in rag_service.chat_stream(
                question=payload.question,
                company_id=payload.company_id,
                year=payload.year,
                top_k=3,
            ):
                yield _to_sse(event["type"], event["data"])
        except Exception as exc:
            yield _to_sse("error", {"message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/param_suggestion/")
async def param_suggestion(payload: ParamSuggestionRequest) -> StreamingResponse:
    prompt = (
        "你是投融资课程AI助教。请仅返回JSON，包含 suggested_value, reason, follow_up_question 三个字段。\n"
        f"参数名: {payload.param_name}\n"
        f"公司ID: {payload.company_id}\n"
        f"行业: {payload.industry or '未知'}\n"
        f"学生输入: {payload.student_input or '无'}"
    )
    messages = [{"role": "user", "content": prompt}]

    return _stream_llm_response(
        messages=messages,
        chunk_builder=lambda text: json.dumps(
            _safe_json_or_default(
                text,
                {
                    "suggested_value": None,
                    "reason": text,
                    "follow_up_question": "你是否考虑了宏观利率与行业风险溢价？",
                },
            ),
            ensure_ascii=False,
        ),
    )


@router.post("/simulate_interview/")
async def simulate_interview(payload: SimulateInterviewRequest) -> StreamingResponse:
    session_id = payload.session_id or uuid.uuid4().hex
    recent_turns = interview_store.get_recent_turns(
        session_id=session_id,
        company_id=payload.company_id,
        role=payload.role,
        rounds=payload.history_rounds,
    )
    history_text = _format_interview_history(recent_turns)

    prompt = (
        "你扮演基金经理或投资总监，请基于上下文给出一句高质量追问。\n"
        f"角色: {payload.role}\n"
        f"公司ID: {payload.company_id}\n"
        f"历史对话(最近{payload.history_rounds}轮):\n{history_text}\n"
        f"本轮学生输入: {payload.context}\n"
        "要求：追问要具体、可回答、避免重复历史追问。"
    )
    messages = [{"role": "user", "content": prompt}]

    async def event_generator():
        try:
            yield _to_sse("chunk", json.dumps({"session_id": session_id}, ensure_ascii=False))

            full_text = ""
            async for token in llm_client.stream_chat(messages=messages):
                full_text += token
                yield _to_sse("token", token)

            question = full_text.strip()
            interview_store.add_turn(
                session_id=session_id,
                company_id=payload.company_id,
                role=payload.role,
                user_context=payload.context,
                ai_question=question,
            )

            yield _to_sse(
                "chunk",
                json.dumps(
                    {
                        "session_id": session_id,
                        "question": question,
                        "history_rounds": payload.history_rounds,
                    },
                    ensure_ascii=False,
                ),
            )
            yield _to_sse("done", {"session_id": session_id})
        except Exception as exc:
            yield _to_sse("error", {"message": str(exc), "session_id": session_id})

    return StreamingResponse(event_generator(), media_type="text/event-stream")



@router.post("/report_pre_grade/")
async def report_pre_grade(payload: ReportPreGradeRequest) -> StreamingResponse:
    prompt = (
        "你是实验报告预评分助手。请仅返回JSON，结构为"
        "{\"grades\": [{\"score\": number, \"comment\": string}], \"total_score\": number}。\n"
        f"report_id: {payload.report_id}\n"
        f"items: {payload.items}"
    )
    messages = [{"role": "user", "content": prompt}]

    return _stream_llm_response(
        messages=messages,
        chunk_builder=lambda text: json.dumps(
            _safe_json_or_default(text, {"grades": [], "total_score": 0, "raw": text}),
            ensure_ascii=False,
        ),
    )


@router.post("/summary/")
async def summary(payload: SummaryRequest) -> StreamingResponse:
    prompt = (
        "请基于企业财报信息生成300字以内背景摘要。\n"
        f"公司ID: {payload.company_id}\n"
        f"年份: {payload.year}"
    )
    messages = [{"role": "user", "content": prompt}]

    return _stream_llm_response(
        messages=messages,
        chunk_builder=lambda text: json.dumps(
            {"summary": text.strip(), "length": len(text.strip())},
            ensure_ascii=False,
        ),
    )


@router.post("/feedback/")
async def feedback(payload: FeedbackRequest) -> StreamingResponse:
    async def event_generator():
        try:
            result = {
                "status": "ok",
                "question_id": payload.question_id,
                "helpful": payload.helpful,
            }
            yield _to_sse("chunk", json.dumps(result, ensure_ascii=False))
            yield _to_sse("done", "")
        except Exception as exc:
            yield _to_sse("error", {"message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
