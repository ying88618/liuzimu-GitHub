# check_all.py — 只检查指定集合(默认 kb_default)
import os
import time
from collections import Counter
from dotenv import load_dotenv
from pymilvus import MilvusClient

load_dotenv()

client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"))

# 要检查的集合名; 改这里即可切换目标
TARGET_COLLECTION = os.getenv("TARGET_COLLECTION", "kb_default")

# 用于分组的候选元数据字段, 兼容新老 schema
_SOURCE_CANDIDATES = ("file_name", "source_file", "doc_id")


def ensure_loaded(col: str, timeout: int = 60) -> bool:
    """确保 collection 已 load 到内存; Milvus 重启后必须重新 load 才能查询"""
    print(f"  load_state: {client.get_load_state(col)}")
    client.load_collection(col)  # 已加载时调用是无害的 no-op
    deadline = time.time() + timeout
    while time.time() < deadline:
        if "Loaded" in str(client.get_load_state(col)):
            return True
        time.sleep(2)
    return False


def available_fields(col: str) -> set:
    desc = client.describe_collection(col)
    return {f["name"] for f in desc.get("fields", [])}


all_collections = client.list_collections()
if TARGET_COLLECTION not in all_collections:
    print(f"✗ 集合 '{TARGET_COLLECTION}' 不存在! 当前库中有: {all_collections}")
else:
    col = TARGET_COLLECTION
    stats = client.get_collection_stats(col)
    print(f"\n=== collection: {col}  (row_count={stats['row_count']}) ===")

    if stats["row_count"] == 0:
        print("  → 集合为空, 没有任何数据。")
    elif not ensure_loaded(col):
        print("  ✗ load 超时, 检查 Milvus 是否完全启动 (docker ps / 等 1 分钟)")
    else:
        fields = available_fields(col)
        src_field = next((c for c in _SOURCE_CANDIDATES if c in fields), None)
        out_fields = [src_field] if src_field else list(fields)
        try:
            # filter="" 匹配全部, 避免老集合无 doc_id 字段时报错
            res = client.query(
                collection_name=col,
                filter="",
                output_fields=out_fields,
                limit=16384,
            )
            if src_field:
                counter = Counter(r.get(src_field) for r in res)
                for name, n in counter.most_common():
                    print(f"  {n:5d} chunks  {name or '未知'}")
                print(f"  → 共 {len(counter)} 个文件, {len(res)} 个 chunk")
            else:
                print(f"  → 共 {len(res)} 个 chunk (无 file_name/source_file/doc_id 字段可分组)")
        except Exception as e:
            print("  无法读取:", e)
