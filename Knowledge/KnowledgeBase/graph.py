from langchain.agents import create_agent

from langchain_core.tools import tool
from .retriever import retrieve
from .web_search import web_search as tavily_web_search
from .llm import llm
import logging
import contextvars

# rerank 分数阈值 —— 决定工具返回哪些文档(分数低于此值即丢弃)。
#
# 必须与当前使用的 rerank 模型匹配: 不同模型的分数尺度差异很大, 沿用旧值会让
# "无关文档被保留"的比例隐性漂移。实测: 从 bge-reranker-v2-m3 换到
# Qwen3-Reranker-8B 后, 若沿用 0.25, 无关文档的平均返回条数由 0.47 升到 1.01;
# 取 0.5 时回到 0.53, 与旧模型在 0.25 时相当, 同时保留精排带来的收益。
# 注意: 更换 rerank 模型后必须重新标定此值。
DEFAULT_SCORE_THRESHOLD = 0.5

_current_collection: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_collection"
)
_current_threshold: contextvars.ContextVar[float] = contextvars.ContextVar(
    "current_threshold", default=DEFAULT_SCORE_THRESHOLD
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("knowledge_agent")


@tool
async def knowledge_base_search(query: str):
    """当用户需要私人知识库信息时调用。

    Args:
        query: 检索用语。尽量写具体、且与资料原文用词接近的描述，
               不要只写一两个关键词。
    """
    collection_name = _current_collection.get()
    score_threshold = _current_threshold.get()
    logger.info("[TOOL CALLED] knowledge_base_search query=%r", query)
    results = await retrieve(
        query,
        collection_name,
        k=6,
        hybrid=True,          # 向量 + BM25 混合, 单一向量通道对专有术语偏弱
        recall_k=100,         # 先宽召回再精排, 保证候选池覆盖
        score_threshold=score_threshold,
    )
    logger.info(
        "[TOOL RETURNED] %d docs (threshold=%.2f)", len(results), score_threshold
    )
    if not results:
        return "(知识库中未找到相关资料)"
    return "\n\n".join(f"来源:{r['file_name']}\n{r['content']}" for r in results)


@tool
async def web_search(query: str):
    """当需要实时/互联网信息，或知识库无相关内容时调用，返回联网检索结果"""
    logger.info("[TOOL CALLED] web_search query=%r", query)
    return await tavily_web_search(query)


def set_request_context(collection_name: str,
                        score_threshold: float = DEFAULT_SCORE_THRESHOLD):
    _current_collection.set(collection_name)
    _current_threshold.set(score_threshold)


AGENT = create_agent(llm, tools=[web_search, knowledge_base_search])


def get_agent():
    """返回全局唯一agent实例"""
    return AGENT
