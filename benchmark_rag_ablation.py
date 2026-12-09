# -*- coding: utf-8 -*-
"""RAG 80 题消融实验评测脚本：对比纯 BM25 / 标题加权 / 三层规则增强 / 稠密向量 / Hybrid RRF。

用法：
  python benchmark_rag_ablation.py              # 离线 5 组消融评测并保存 data/rag_ablation_result.json
  python benchmark_rag_ablation.py --no-save    # CI 门禁用，不写入磁盘结果文件
  python benchmark_rag_ablation.py --online     # 若配置 EMBEDDING_API_KEY，向量路切到 OpenAI 兼容模型
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from benchmark_full import B_CASES  # noqa: E402
from rag.retriever import (  # noqa: E402
    ApiReranker,
    BM25Retriever,
    CharNgramDenseEmbedder,
    HybridRetriever,
    LexicalCrossReranker,
    OpenAIEmbedder,
    VectorRetriever,
)

RESULT_FILE = Path(__file__).parent / "data" / "rag_ablation_result.json"

# 45 条困难/跨表述评测用例（均基于 rag/corpus/*.txt 真实章节编写）
# 格式：(query, expected_doc, anchor_word, note)
HARD_CASES = [
    # --- 1. 手册原理/报警与口语表达（manual_alarm_codes.txt & manual_alarm_codes_ext.txt） ---
    ("电柜里面断完电之后还要等几分钟再碰电容", ("manual_alarm_codes.txt", "maintenance_general.txt"), "5 分钟", "母线电容放电时长"),
    ("换刀的时候气压最低要打到多少兆帕", ("manual_alarm_codes.txt", "vmc850_maintenance.txt"), "0.6", "换刀最低气压"),
    ("机床提示 350 或者 351 是哪里断了信号", "manual_alarm_codes_ext.txt", "编码器", "350/351 编码器"),
    ("换编码器电池的时候能不能先把总电源拉掉", ("manual_alarm_codes_ext.txt", "maintenance_general.txt"), "上电", "带电换电池铁律"),
    ("轴撞到硬限位 500 报警了能直接手动硬顶回去吗", "manual_alarm_codes_ext.txt", "反向", "超程禁强行顶开"),
    ("报 410 V-READY OFF 伺服没准备好先查什么", "manual_alarm_codes_ext.txt", "急停", "410 排查首步"),
    ("夏天下午电柜老报温度太高要怎么排查", "manual_alarm_codes_ext.txt", "风扇", "电柜过热"),
    ("加工表面有规律波纹振纹怎么一步步查", "manual_alarm_codes_ext.txt", "悬伸", "主轴振纹"),
    ("主轴抓不住刀老掉刀有可能是哪三个毛病", "manual_alarm_codes_ext.txt", "拉钉", "掉刀三诱因"),
    ("每天润滑油报警响好几次间隔时间太短", "manual_alarm_codes_ext.txt", "分配器", "润滑报警频繁"),
    ("清理排屑机缠住的铁屑之前必须先干嘛", ("manual_alarm_codes_ext.txt", "maintenance_general.txt"), "断电", "排屑安全"),
    ("能把安全门开关短接掉先干活吗", ("manual_alarm_codes_ext.txt", "maintenance_general.txt"), "短接", "安全门红线"),
    ("加工出来的工件轮廓让刀、表面光洁度差怎么查", "manual_alarm_codes_ext.txt", "镶条", "让刀粗糙度"),
    ("进线供电电压不稳会报什么故障怎么查", "manual_alarm_codes_ext.txt", "三相", "电源电压异常"),
    ("机床周边地上老漏水冷却液掉得快怎么查", "manual_alarm_codes_ext.txt", "快插接头", "冷却液泄漏"),
    ("断电之后程序没了参数丢了能不能凭记忆重填", "manual_alarm_codes_ext.txt", "备份", "数据丢失恢复"),
    ("回零不准报 090 报警一般先查哪", "manual_alarm_codes_ext.txt", "撞块", "参考点 090"),
    ("主轴外壳烫手温度升得快先查轴承还是水箱", "manual_alarm_codes.txt", "冷却", "主轴过热先易后难"),
    ("X 轴电机没劲转不动还报 432 先看哪里", "manual_alarm_codes.txt", "端子", "432 过载口语"),

    # --- 2. 历史维修案例跨表述（repair_history.txt & repair_history_ext.txt） ---
    ("之前 3 号机开机 431 过载氧化接触不良那次怎么修好的", "repair_history.txt", "打磨", "431 端子氧化案例"),
    ("5 号机刚一动就报 X03 拖链磨破线那条维修记录", "repair_history.txt", "屏蔽层", "X03 拖链案例"),
    ("以前 5 号机刀号对不上错位那次是怎么解决的", "repair_history.txt", "原点回归", "刀号错位案例"),
    ("1 号机主轴发烫 751 水箱里塞满棉絮那次记录", "repair_history.txt", "棉絮", "751 滤网案例"),
    ("Y 轴导轨吱吱响还一顿一顿爬行那次最后怎么修的", "repair_history.txt", "分配器", "导轨异响爬行案例"),
    ("X 轴反向有闷响打表同轴度超差那次记录", "repair_history.txt", "联轴器", "联轴器松动案例"),
    ("2 号机孔加工尺寸越走越偏最后调了什么", "repair_history.txt", "预拉伸", "丝杠预拉伸案例"),
    ("4 号机卡盘压力只有 2.8 MPa 上不去那次补了什么油", "repair_history.txt", "L-HM 46", "卡盘补液压油案例"),
    ("8 号机或者 1 号机喷淋压力变小工件粘屑那次怎么修的", "repair_history.txt", "喷嘴", "喷嘴半堵案例"),
    ("之前 1 号机报 351 接头进油污回零异常那次记录", "repair_history_ext.txt", "防油包扎", "351 案例"),
    ("回零之后首件差了 0.02 毫米撞块松了那次案例", "repair_history_ext.txt", "螺纹胶", "撞块松动案例"),
    ("下午老报 410 驱动器粉尘堵住风道那次怎么修好的", "repair_history_ext.txt", "风扇", "410 粉尘案例"),
    ("工件表面振纹是因为悬伸太长那次怎么改的", "repair_history_ext.txt", "短刀杆", "装夹悬伸案例"),
    ("换刀掉刀砸到工件上拉钉起毛刺那条记录", "repair_history_ext.txt", "BT40", "拉钉磨损案例"),
    ("5 号机 IO 通讯老断线接点发黑那次维修记录", "repair_history_ext.txt", "动力线", "IO 干扰案例"),
    ("主轴定向不准换刀磕碰码盘积灰那次怎么处理的", "repair_history_ext.txt", "码盘", "定向编码器案例"),
    ("周一开机程序丢了电池电压早就不够那次记录", "repair_history_ext.txt", "电池", "数据丢失案例"),
    ("4 号机左后方地面渗冷却液最后发现哪老化了", "repair_history_ext.txt", "密封条", "冷却液渗漏案例"),
    ("晚上用电高峰照明一闪机床报电压异常那次案例", "repair_history_ext.txt", "稳压装置", "电网波动案例"),

    # --- 3. 周期保养与点检规范（vmc850_maintenance.txt & maintenance_general.txt） ---
    ("早上开机前润滑油箱该加几号导轨油", "vmc850_maintenance.txt", "VG68", "每日点检油号"),
    ("空调冷凝器积尘和拖链外皮磨损是哪个周期的保养项目", "maintenance_general.txt", "季度", "季度保养"),
    ("半年保养的时候 IO 板接插件和限位开关要查什么", "maintenance_general.txt", "半年", "半年保养"),
    ("年度大保养里面水平复测和拉刀力测试有哪些要求", "maintenance_general.txt", "年度", "年度保养"),
    ("对刀仪重复精度要拿什么校验、多长时间测一次", "maintenance_general.txt", "量块", "精度基准"),
    ("系统参数备份演练和修改前备份的制度规范是什么", "maintenance_general.txt", "双份", "数据备份制度"),
    ("每天开机空转几分钟听异音、切削液几个月换一次", "vmc850_maintenance.txt", "10 分钟", "VMC850 日常与更换"),
]

STANDARD_CASES = [(q, doc, anchor, "standard", note) for q, doc, anchor, note in B_CASES]
ALL_CASES = STANDARD_CASES + [(q, doc, anchor, "hard", note) for q, doc, anchor, note in HARD_CASES]


def _doc_match(hit_doc: str, expected) -> bool:
    if isinstance(expected, tuple):
        return hit_doc in expected
    return hit_doc == expected


def _eval_retriever(name: str, retriever, cases: list[tuple]) -> dict:
    latencies: list[float] = []
    by_tier = {"standard": [], "hard": [], "all": []}
    misses: list[dict] = []

    for query, expected_doc, anchor, tier, note in cases:
        t0 = time.perf_counter()
        hits = retriever.search(query, top_k=3)
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)

        r1 = bool(hits and _doc_match(hits[0]["doc"], expected_doc))
        r3 = any(_doc_match(h["doc"], expected_doc) for h in hits)
        mrr = 0.0
        for rank, h in enumerate(hits, 1):
            if _doc_match(h["doc"], expected_doc):
                mrr = 1.0 / rank
                break
        a1 = bool(hits and anchor in hits[0]["text"])
        a3 = any(anchor in h["text"] for h in hits)

        row = {"r1": r1, "r3": r3, "mrr": mrr, "a1": a1, "a3": a3}
        by_tier[tier].append(row)
        by_tier["all"].append(row)
        if not r1:
            misses.append({
                "tier": tier, "query": query, "expected": expected_doc,
                "got": [h["doc"] for h in hits], "note": note,
            })

    def _agg(rows: list[dict]) -> dict:
        n = max(len(rows), 1)
        return {
            "count": len(rows),
            "recall_at_1": round(100 * sum(r["r1"] for r in rows) / n, 1),
            "recall_at_3": round(100 * sum(r["r3"] for r in rows) / n, 1),
            "mrr_at_3": round(sum(r["mrr"] for r in rows) / n, 4),
            "anchor_at_1": round(100 * sum(r["a1"] for r in rows) / n, 1),
            "anchor_at_3": round(100 * sum(r["a3"] for r in rows) / n, 1),
        }

    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))
    return {
        "config": name,
        "all": _agg(by_tier["all"]),
        "standard": _agg(by_tier["standard"]),
        "hard": _agg(by_tier["hard"]),
        "avg_ms": round(sum(latencies) / max(len(latencies), 1), 3),
        "p95_ms": round(lat_sorted[p95_idx], 3) if lat_sorted else 0.0,
        "recall1_miss_count": len(misses),
        "misses_sample": misses[:5],
    }


def _build_embedder(online: bool):
    api_key = os.environ.get("EMBEDDING_API_KEY", "").strip()
    if online and api_key:
        base_url = os.environ.get("EMBEDDING_BASE_URL", "").strip() or "https://api-inference.modelscope.cn/v1"
        model = os.environ.get("EMBEDDING_MODEL", "").strip() or "BAAI/bge-m3"
        return OpenAIEmbedder(api_key=api_key, base_url=base_url, model=model)
    return CharNgramDenseEmbedder(dim=2048)


def _build_reranker(online: bool):
    api_key = os.environ.get("RERANK_API_KEY", "").strip()
    if online and api_key:
        endpoint = os.environ.get("RERANK_ENDPOINT", "").strip() or "https://api.siliconflow.cn/v1/rerank"
        model = os.environ.get("RERANK_MODEL", "").strip() or "BAAI/bge-reranker-v2-m3"
        return ApiReranker(api_key=api_key, endpoint=endpoint, model=model)
    return LexicalCrossReranker()


def run_ablation(online: bool = False) -> dict:
    embedder = _build_embedder(online=online)
    reranker = _build_reranker(online=online)
    vec = VectorRetriever(embedder=embedder, use_intent_routing=False)
    bm25_3layer = BM25Retriever(use_title_boost=True, use_intent_routing=True, use_synonyms=True)

    configs = [
        ("raw_bm25", "纯 BM25（无增强）", BM25Retriever(use_title_boost=False, use_intent_routing=False, use_synonyms=False)),
        ("bm25_title", "BM25 + 标题加权", BM25Retriever(use_title_boost=True, use_intent_routing=False, use_synonyms=False)),
        ("bm25_3layer", "BM25 + 三层规则增强", bm25_3layer),
        ("dense_vector", f"纯稠密向量 ({embedder.name})", vec),
        ("hybrid_rrf", "Hybrid (BM25三层 + 向量 RRF)", HybridRetriever(bm25=bm25_3layer, vector=vec, rrf_k=60)),
        ("hybrid_rerank", f"Hybrid + 两阶段精排 ({reranker.name})", HybridRetriever(bm25=bm25_3layer, vector=vec, rrf_k=60, reranker=reranker)),
    ]
    results = []
    for key, label, ret in configs:
        res = _eval_retriever(key, ret, ALL_CASES)
        res["label"] = label
        results.append(res)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_cases": len(ALL_CASES),
        "standard_cases": len(STANDARD_CASES),
        "hard_cases": len(HARD_CASES),
        "embedder": embedder.name,
        "reranker": reranker.name,
        "results": results,
    }


def print_report(report: dict) -> None:
    print(f"=== RAG 消融评测（共 {report['total_cases']} 题：标准 {report['standard_cases']} + 困难 {report['hard_cases']}） | Embedder: {report['embedder']} ===")
    header = "| 配置 | All R@1 | All R@3 | All MRR@3 | Hard R@1 | Hard MRR@3 | Anchor@3 | Avg(ms) |"
    sep = "|---|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for r in report["results"]:
        a, h = r["all"], r["hard"]
        print(
            f"| {r['label']} | {a['recall_at_1']}% | {a['recall_at_3']}% | {a['mrr_at_3']:.4f} | "
            f"{h['recall_at_1']}% | {h['mrr_at_3']:.4f} | {a['anchor_at_3']}% | {r['avg_ms']} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Maint-Agent RAG 80 题消融实验")
    parser.add_argument("--online", action="store_true", help="若设置 EMBEDDING_API_KEY 则启用在线向量模型")
    parser.add_argument("--no-save", action="store_true", help="仅终端输出，不写磁盘 JSON")
    args = parser.parse_args()

    report = run_ablation(online=args.online)
    print_report(report)
    if not args.no_save:
        RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {RESULT_FILE}")


if __name__ == "__main__":
    main()
