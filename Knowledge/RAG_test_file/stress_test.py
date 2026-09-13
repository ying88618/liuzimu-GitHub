"""
stress_test.py — 并发压测(双目标: 端到端 Java 服务 / Python Agent 服务)

相比旧版 stress_test_8071.py 的改进:
  1. 支持 --target java|python, 两套请求体字段自动适配(驼峰 / 下划线)
  2. 【失败即停】前 N 个请求若全部失败(典型: token 过期返回 401), 立即中止并报告,
     不再把剩余请求白白打完 —— 避免"跑完 200 次才发现全是 401"
  3. 增加 P99 / 吞吐 / 首 token 延迟分位, 并按并发档位横向输出
  4. 增加 --cross-talk 串库检测模式: 每个会话先埋一个唯一代号让模型复述,
     下一轮再问它 —— 若不同会话互相污染, 代号会串。这是"并发零串库"的直接验证。

用法:
    # 吞吐压测(端到端, 需有效 token)
    python stress_test.py --target java --concurrency 20 --total 200 --token <JWT>

    # 吞吐压测(Python 直连, 无需鉴权)
    python stress_test.py --target python --concurrency 20 --total 200

    # 串库检测
    python stress_test.py --target python --cross-talk --sessions 10

    # 多档并发扫描
    python stress_test.py --target python --sweep 1,5,10,20,50 --total-per-level 40
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import datetime

import httpx

JAVA_URL = "http://localhost:8071/chat/stream"
PY_URL = "http://localhost:8000/chat/stream"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "Test_result")

QUESTIONS = [
    "什么是知识库检索？",
    "请介绍一下项目的核心功能。",
    "如何配置向量数据库连接？",
    "RAG 问答的流程是什么？",
    "重排序模型有什么作用？",
    "如何评估回答的可答性？",
]


def build_payload(target: str, question: str, session_id: str) -> dict:
    if target == "java":
        # Java ChatRequest: 驼峰; userId 由 ThreadLocal 登录态注入, 不需传
        return {"sessionId": session_id, "question": question,
                "collectionName": "kb_default"}
    # Python ChatRequest: 下划线
    return {"session_id": session_id, "user_id": 9999, "question": question,
            "collection_name": "kb_default"}


async def fire_once(client: httpx.AsyncClient, url: str, headers: dict,
                    payload: dict) -> dict:
    rec = {"status": None, "ok": False, "error": None,
           "first_token_latency": None, "total_latency": None,
           "chunks": 0, "bytes": 0, "text": ""}
    t0 = time.perf_counter()
    try:
        first_seen = False
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            rec["status"] = resp.status_code
            async for chunk in resp.aiter_text():
                if not chunk:
                    continue
                rec["bytes"] += len(chunk.encode("utf-8"))
                rec["chunks"] += 1
                rec["text"] += chunk          # 串库检测需要正文, 统计时可忽略
                if not first_seen:
                    first_seen = True
                    rec["first_token_latency"] = time.perf_counter() - t0
            rec["ok"] = resp.status_code < 400
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["total_latency"] = time.perf_counter() - t0
    return rec


def pct(sorted_vals: list, p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] if f == c else \
        sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


async def run_level(url: str, headers: dict, target: str, concurrency: int,
                    total: int, timeout: float, fail_fast_n: int) -> dict:
    """跑一个并发档位, 返回统计结果"""
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)
    results: list = []
    aborted = None

    limits = httpx.Limits(max_connections=concurrency * 2,
                          max_keepalive_connections=concurrency * 2)

    async def worker():
        nonlocal aborted
        while aborted is None:
            try:
                idx = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            payload = build_payload(target, QUESTIONS[idx % len(QUESTIONS)],
                                    f"stress-{concurrency}-{idx}")
            rec = await fire_once(client, url, headers, payload)
            results.append(rec)
            # 【失败即停】开头连续失败 -> 立刻中止(典型场景: token 过期返回 401)
            if aborted is None and len(results) >= fail_fast_n:
                if all(not r["ok"] for r in results[:fail_fast_n]):
                    aborted = f"前 {fail_fast_n} 个请求全部失败, 已中止"
                    return
            queue.task_done()

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), limits=limits) as client:
        wall0 = time.perf_counter()
        tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await asyncio.gather(*tasks, return_exceptions=True)
        if aborted is None:
            try:
                await queue.join()
            except Exception:  # noqa: BLE001
                pass
        wall = time.perf_counter() - wall0

    ok = [r for r in results if r["ok"]]
    lat = sorted(r["total_latency"] for r in results)
    ftl = sorted(r["first_token_latency"] for r in results
                 if r["first_token_latency"] is not None)
    status = {}
    for r in results:
        status[str(r["status"])] = status.get(str(r["status"]), 0) + 1
    return {
        "concurrency": concurrency, "total": len(results), "ok": len(ok),
        "failed": len(results) - len(ok),
        "success_rate": len(ok) / len(results) if results else 0.0,
        "wall": wall, "qps": len(results) / wall if wall else 0.0,
        "p50": pct(lat, .50), "p90": pct(lat, .90), "p95": pct(lat, .95),
        "p99": pct(lat, .99), "max": max(lat) if lat else 0.0,
        "ftl_p50": pct(ftl, .50), "ftl_p95": pct(ftl, .95),
        "status": status, "aborted": aborted, "raw": results,
    }


def print_level(s: dict):
    print(f"\n  并发 {s['concurrency']:<4} 请求 {s['total']:<5} "
          f"成功 {s['ok']:<5} 失败 {s['failed']:<4} "
          f"成功率 {s['success_rate']:>6.1%}  墙钟 {s['wall']:>6.1f}s  "
          f"QPS {s['qps']:>6.2f}")
    print(f"           总延迟 P50 {s['p50']*1000:>7.0f}ms  P90 {s['p90']*1000:>7.0f}ms  "
          f"P95 {s['p95']*1000:>7.0f}ms  P99 {s['p99']*1000:>7.0f}ms  "
          f"max {s['max']*1000:>7.0f}ms")
    if s["ftl_p50"]:
        print(f"           首token P50 {s['ftl_p50']*1000:>6.0f}ms  "
              f"P95 {s['ftl_p95']*1000:>7.0f}ms")
    if s["status"]:
        print(f"           状态码分布 {s['status']}")
    if s["aborted"]:
        print(f"           ⚠️  {s['aborted']}")


async def cross_talk_check(url: str, headers: dict, target: str, sessions: int,
                           timeout: float) -> dict:
    """串库检测: 每会话埋唯一代号 -> 下一轮问代号 -> 校验是否串到别的会话

    若并发下出现会话污染, 模型会把 A 会话的代号说成 B 会话的 —— 这是"零串库"的直接反证。
    """
    limits = httpx.Limits(max_connections=sessions * 2,
                          max_keepalive_connections=sessions * 2)
    codes = [f"AGRICODE{i:03d}" for i in range(sessions)]

    async def one(i: int):
        sid = f"crosstalk-{i}"
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout),
                                     limits=limits) as c:
            # 第 1 轮: 埋代号
            await fire_once(c, url, headers,
                            build_payload(target,
                                          f"请记住一个代号：{codes[i]}。只需回复“已记录”。", sid))
            # 第 2 轮: 问代号
            rec = await fire_once(c, url, headers,
                                  build_payload(target, "我刚才让你记住的代号是什么？只回复代号。", sid))
        return i, rec

    out = await asyncio.gather(*[one(i) for i in range(sessions)],
                              return_exceptions=True)
    wrong = []
    for item in out:
        if isinstance(item, Exception):
            wrong.append((None, f"异常: {item}"))
            continue
        i, rec = item
        body = rec.get("text", "")   # SSE 原始正文, 代号会原样出现在 token 内容里
        hit_self = codes[i] in body
        hit_other = [codes[j] for j in range(sessions) if j != i and codes[j] in body]
        if not hit_self or hit_other:
            wrong.append((i, f"期望 {codes[i]}, 实际命中 {hit_other or '无'}, 全文={body[:120]}"))
    return {"sessions": sessions, "wrong": wrong}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["java", "python"], default="python")
    ap.add_argument("--token", default="", help="java 目标的 JWT")
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--total", type=int, default=200)
    ap.add_argument("--sweep", default="", help="多档并发, 如 1,5,10,20")
    ap.add_argument("--total-per-level", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--fail-fast-n", type=int, default=5)
    ap.add_argument("--cross-talk", action="store_true")
    ap.add_argument("--sessions", type=int, default=10)
    args = ap.parse_args()

    url = JAVA_URL if args.target == "java" else PY_URL
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.target == "java":
        if not args.token:
            raise SystemExit("java 目标需要 --token（JWT）；可先用 --target python 直压 Agent 服务")
        headers["Authorization"] = args.token

    print("=" * 78)
    print(f"压测目标: {args.target}  {url}")
    print("=" * 78)

    if args.cross_talk:
        print(f"\n串库检测: {args.sessions} 个会话并发(每会话 2 轮: 埋代号 -> 复述代号)")
        r = asyncio.run(cross_talk_check(url, headers, args.target,
                                        args.sessions, args.timeout))
        if not r["wrong"]:
            print(f"  ✅ {r['sessions']} 个会话全部正确复述各自代号, 未发现串库")
        else:
            print(f"  ❌ 发现 {len(r['wrong'])} 个异常会话:")
            for i, msg in r["wrong"]:
                print(f"     session {i}: {msg}")
        return

    levels = [int(x) for x in args.sweep.split(",") if x] if args.sweep \
        else [args.concurrency]
    summary = []
    for lv in levels:
        total = args.total if not args.sweep else args.total_per_level
        s = asyncio.run(run_level(url, headers, args.target, lv, total,
                                  args.timeout, args.fail_fast_n))
        print_level(s)
        summary.append({k: v for k, v in s.items() if k != "raw"})
        if s["aborted"]:
            print("\n  ⚠️  已在首个档位中止, 不再继续后续档位。")
            break

    print("\n" + "=" * 78)
    print(f"{'并发':>6}{'请求':>7}{'成功':>7}{'成功率':>9}{'QPS':>9}"
          f"{'P50(ms)':>10}{'P95(ms)':>10}{'P99(ms)':>10}")
    print("-" * 78)
    for s in summary:
        print(f"{s['concurrency']:>6}{s['total']:>7}{s['ok']:>7}"
              f"{s['success_rate']:>9.1%}{s['qps']:>9.2f}"
              f"{s['p50']*1000:>10.0f}{s['p95']*1000:>10.0f}{s['p99']*1000:>10.0f}")
    print("=" * 78)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"stress_{args.target}_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"target": args.target, "summary": summary}, f,
                  ensure_ascii=False, indent=1)
    print(f"汇总已导出: {out}")


if __name__ == "__main__":
    main()
