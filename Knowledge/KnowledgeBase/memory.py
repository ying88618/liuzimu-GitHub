import os
import json
from dotenv import load_dotenv

load_dotenv()

import redis

_redis = redis.Redis.from_url(
    os.getenv("REDIS_URL"),
    decode_responses=True,
)

HISTORY_TTL = int(os.getenv("CHAT_HISTORY_TTL", "1800"))


def _key(user_id: int, session_id: str) -> str:
    return f"user_memory:{user_id}:{session_id}"


def load_history(user_id: int, session_id: str, n: int = 10) -> list[dict]:
    """取对话历史, 按时间正序返回 [{role, content}]

    【首条常驻】会话的第一条 user 消息往往承载最关键的背景信息(用户最初的问题、
    原始材料), 后续轮次多半只是追问。若只取"最近 n 条", 轮次一多首条就会被挤出
    窗口, 模型从此丢失原始上下文。故策略为: 首条 + 最近 (n-1) 条。
    """
    key = _key(user_id, session_id)
    total = _redis.llen(key)
    if total <= n:
        raw = _redis.lrange(key, 0, -1)
    else:
        raw = _redis.lrange(key, 0, 0) + _redis.lrange(key, -(n - 1), -1)

    out = []
    for item in raw:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError:
            continue
    # 保证序列不以 assistant 开头(流式中断会留下不配对的尾巴)
    while out and out[0].get("role") != "user":
        out.pop(0)
    return out


def append_turn(user_id: int, session_id: str, role: str, content: str) -> None:
    """追加一条对话，并刷新TTL"""
    _redis.rpush(
        _key(user_id, session_id),
        json.dumps({"role": role, "content": content}, ensure_ascii=False),
    )

    _redis.expire(_key(user_id, session_id), HISTORY_TTL)
