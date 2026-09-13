import json
import asyncio
import logging
from fastapi import FastAPI
from langchain_core.messages import AIMessageChunk
from sse_starlette.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

from .llm import SYSTEM_PROMPT
from .graph import DEFAULT_SCORE_THRESHOLD, get_agent, set_request_context
from .memory import load_history, append_turn

logger = logging.getLogger("knowledge_agent")

app = FastAPI(title="Knowledge Chat")


class ChatRequest(BaseModel):
    session_id: str
    user_id: int
    question: str
    collection_name: str


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):

    user_text = req.question

    history = load_history(req.user_id, req.session_id, n=6)
    append_turn(req.user_id, req.session_id, "user", user_text)

    agent = get_agent()
    config = {"configurable": {"score_threshold": DEFAULT_SCORE_THRESHOLD}}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history
    messages.append({"role": "user", "content": user_text})

    async def event_generator():
        set_request_context(req.collection_name,
                            score_threshold=DEFAULT_SCORE_THRESHOLD)

        full = []
        try:
            async for msg_chunk, _meta in agent.astream(
                {"messages": messages},
                config=config,
                stream_mode="messages",
            ):
                # stream_mode="messages" 会把 ToolMessage 一并流出(检索到的文档原文、
                # 联网搜索结果)。若不过滤, 这些原始内容会被当成"回答"推给前端,
                # 并被 append_turn 写进对话历史, 污染后续多轮的记忆。
                # 只放行模型自身产生的文本块。
                if not isinstance(msg_chunk, AIMessageChunk):
                    continue
                text = getattr(msg_chunk, "content", "")
                if text and isinstance(text, str):
                    full.append(text)
                    yield ServerSentEvent(
                        data={"type": "token", "content": text}
                    )

            append_turn(req.user_id, req.session_id, "assistant", "".join(full))
            yield ServerSentEvent(
                data={"type": "done", "content": "".join(full)}
            )

        except asyncio.CancelledError:
            logger.info("SSE client disconnected, abort streaming.")
            raise

    return EventSourceResponse(
        event_generator(),
        media_type="text/event-stream",
        ping=15,
    )
