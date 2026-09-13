import asyncio
import logging
import os
import httpx
from .vectorstore import build_vs
from .bm25_index import get_bm25

logger = logging.getLogger(__name__)

RERANK_API = os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# 复用连接池; 按事件循环缓存, 避免跨 loop 复用报 "Event loop is closed"
_client: "httpx.AsyncClient | None" = None
_client_loop = None


def _get_client() -> httpx.AsyncClient:
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client.is_closed or _client_loop is not loop:
        _client = httpx.AsyncClient(timeout=30)
        _client_loop = loop
    return _client


async def _rerank(query: str, docs: list[str], top_n: int, retries: int = 5):
    """调用 rerank API, 返回 [{"index": i, "relevance_score": s}, ...]; 失败返回 None

    【必须用异步客户端】同步 httpx.post 会阻塞事件循环, 使调用方并发退化为串行:
    实测吞吐 0.71/s(同步) vs 9.58/s(异步), 差 10 倍; 且高并发下超时失败率上升,
    而调用方(_rerank 失败即降级)拿不到 score, 会引起下游 KeyError。

    【必须指数退避重试】该接口在持续负载下会返回 429 Too Many Requests, 且限流是
    "账户级/持续一段时间"而非单次抖动 —— 短退避(0.4s)完全无效, 实测连续 3 次全失败。
    一旦最终失败, 调用方会静默降级为 RRF 排序: 分数被补成 0.0、丢失精排效果,
    评测指标随之失真(实测降级率可达 15%~63%)。故退避需足够长以跨过限流窗口。
    """
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = await _get_client().post(
                f"{RERANK_API}/rerank",
                headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
                json={
                    "model": RERANK_MODEL,
                    "query": query,
                    "documents": docs,
                    "top_n": top_n,
                    "return_documents": False,
                },
            )
            resp.raise_for_status()
            return resp.json()["results"]
        except Exception as e:
            last_err = e
            if attempt < retries:
                # 指数退避: 1,2,4,8,16s, 用于跨过 429 的限流窗口
                await asyncio.sleep(min(2 ** attempt, 16))
    logger.warning("rerank 连续 %d 次失败, 降级为 RRF 排序: %s: %s",
                   retries + 1, type(last_err).__name__, last_err)
    return None  # 失败时降级为双塔排序


def _rrf_fusion(lists: list[list[dict]], rank_constant: int = 60) -> list[dict]:
    """按排名融合检索结果"""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for lst in lists:
        for rank, item in enumerate(lst):
            key = item["content"][:200]
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank + 1)
            items[key] = item
    ordered = sorted(scores, key=lambda k: -scores[k])
    return [items[k] for k in ordered]


async def retrieve(
    question: str,
    collection_name: str,
    k: int = 4,
    score_threshold: float | None = None,
    recall_k: int = 20,
    hybrid: bool = False,
) -> list[dict]:
    """两阶段检索: 向量召回 Top-recall_k → rerank 精排 → 取 Top-k"""
    vs = build_vs(collection_name)
    docs_and_scores = await vs.asimilarity_search_with_score(question, k=recall_k)
    vec_cands = []
    for d, s in docs_and_scores:
        meta = dict(d.metadata or {})
        # 来源字段命名兼容: 有的库写 file_name, 有的写 source_file
        src = meta.get("file_name") or meta.get("source_file") or "未知"
        vec_cands.append(
            {
                **meta,                 # 透传库里的业务字段
                "content": d.page_content,
                "file_name": src,       # 统一命中字段
                "source_file": src,
                "score": float(s),
            }
        )

    if hybrid:
        bm_cands = get_bm25(collection_name).search(question, k=recall_k)
        candidates = _rrf_fusion([vec_cands, bm_cands])[:recall_k]
    else:
        candidates = vec_cands

    if not candidates:
        return []

    ranked = await _rerank(question, [c["content"] for c in candidates], k)
    if ranked is not None:
        results = []
        for r in ranked:
            c = dict(candidates[r["index"]])
            c["score"] = float(r["relevance_score"])
            results.append(c)
    else:
        results = candidates[:k]  # 降级: 双塔
        # BM25 通道进来的候选没有 score 字段, 补默认值, 否则下游 res[0]["score"] 会 KeyError
        for r in results:
            r.setdefault("score", 0.0)
        if score_threshold is not None:
            results = [r for r in results if r["score"] >= score_threshold]
    return results
