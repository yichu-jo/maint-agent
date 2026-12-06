# -*- coding: utf-8 -*-
"""全链路离线评测脚本（国赛版）：故障匹配 / RAG 检索 / 确定性链路端到端。

三个套件全部确定性执行（不调用 LLM API），可重复、可回归：
  A. fault_match   —— 报警码精确 / 现象口语 / 变体表述 / 干扰拒判，Top-1 命中率 + 拒判正确率
  B. rag_retrieval —— BM25 文档级 Recall@1/@3 + 锚点词命中
  C. pipeline_e2e  —— 匹配→成本门控排序→FSM 防跳步全周期，含安全红线指标（必须 100%）

用法：python benchmark_full.py            # 跑全部套件
      python benchmark_full.py A B        # 只跑指定套件
结果：data/benchmark_full_result.json
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fsm import StepFSM, is_high_risk, build_from_cause  # noqa: E402
from kg.graph import FaultTree  # noqa: E402
from rag.retriever import BM25Retriever  # noqa: E402

RESULT_FILE = Path(__file__).parent / "data" / "benchmark_full_result.json"


# ============ 套件 A：故障匹配评测集 ============
# (查询, 期望故障ID 或 None, 类别, 说明)
A_CASES = [
    # A1 报警码精确（强证据）
    ("开机就报 431 报警，X 轴不动作", "F_SERVO_OVERLOAD", "报警码", "431"),
    ("屏幕显示报警 432 伺服过载", "F_SERVO_OVERLOAD", "报警码", "432"),
    ("报 X03 伺服过载，一动就报警", "F_SERVO_OVERLOAD", "报警码", "X03"),
    ("报 506 润滑压力异常，导轨有点干", "F_LUB_PRESSURE", "报警码", "506"),
    ("507 润滑单元报警了", "F_LUB_PRESSURE", "报警码", "507"),
    ("主轴运行一小时后报 751 过热", "F_SPINDLE_OVERHEAT", "报警码", "751"),
    ("752 主轴温度报警，外壳发烫", "F_SPINDLE_OVERHEAT", "报警码", "752"),
    # A2 现象口语（无报警码，靠关键词+二元组）
    ("加工出来的零件尺寸慢慢变大，也没有报警提示", "F_SIZE_DRIFT", "现象口语", "尺寸漂移"),
    ("孔径越加工越大，冷机后首件又合格了", "F_SIZE_DRIFT", "现象口语", "热漂移案例口语"),
    ("换刀换到一半机械手停住了，主轴也起不来", "F_TOOLCHANGE_FAIL", "现象口语", "换刀失败"),
    ("刀库卡刀了，机械手停在半途", "F_TOOLCHANGE_FAIL", "现象口语", "卡刀"),
    ("工作台移动时导轨那边吱吱响，还有停顿爬行", "F_AXIS_NOISE", "现象口语", "轴异响"),
    ("X 轴低速走的时候一顿一顿的，还有异响", "F_AXIS_NOISE", "现象口语", "爬行"),
    ("机床报气压不足，换刀和吹屑都没力了", "F_AIR_PRESSURE", "现象口语", "气源"),
    ("切削液喷不出来，液位看着也不低，加工区温度上来了", "F_COOLANT_LOW", "现象口语", "冷却液"),
    ("喷淋压力明显变小，工件上粘屑", "F_COOLANT_LOW", "现象口语", "喷嘴堵塞口语"),
    ("刀架转过去之后锁不紧，程序提示刀号错误", "F_TURRET_INDEX", "现象口语", "刀架转位"),
    ("电动刀架转位后偶尔不到位，重试又能过", "F_TURRET_INDEX", "现象口语", "转位间歇"),
    ("卡盘夹不住工件，夹紧压力上不来", "F_CHUCK_CLAMP", "现象口语", "卡盘"),
    ("程序拒绝启动，说卡盘夹紧信号异常", "F_CHUCK_CLAMP", "现象口语", "夹紧信号"),
    ("主轴有异响，加工精度也下降了", "F_REFLOW_001", "现象口语", "回流故障1"),
    ("切削液闻着发臭，工件表面有点生锈", "F_REFLOW_002", "现象口语", "回流故障2"),
    ("液压站压力飘忽不定，卡盘夹紧力一会儿大一会儿小", ("F_REFLOW_003", "F_CHUCK_CLAMP"), "现象口语", "歧义：两故障均合理"),
    ("导轨润滑压力上不去，怕把丝杠拉伤", "F_LUB_PRESSURE", "现象口语", "润滑口语"),
    ("主轴烫手，温度有点高", "F_SPINDLE_OVERHEAT", "现象口语", "主轴过热口语"),
    ("X 轴电机好像过载了，转不动还伴着异响", "F_SERVO_OVERLOAD", "现象口语", "过载口语"),
    # A3 变体表述（部分关键词/换个说法）
    ("润划系统压力异常怎么回事", "F_LUB_PRESSURE", "变体表述", "错字：润划"),
    ("换刀失败 / 刀库卡住怎么处理", "F_TOOLCHANGE_FAIL", "变体表述", "卡住变体"),
    ("加工尺寸老是不稳定，超差了", "F_SIZE_DRIFT", "变体表述", "超差变体"),
    ("气源报警了，气压上不去", "F_AIR_PRESSURE", "变体表述", "气源报警"),
    ("冷却液液位低了要加吗", "F_COOLANT_LOW", "变体表述", "液位"),
    ("卡盘夹紧不行了，压力低", "F_CHUCK_CLAMP", "变体表述", "夹紧口语"),
    # A4 干扰拒判（期望不匹配任何故障）
    ("今天车间温度怎么样", None, "干扰拒判", "无关句"),
    ("帮我查一下 7014C 轴承的库存", None, "干扰拒判", "备件查询"),
    ("机房编号是 7510，去那边集合", None, "干扰拒判", "子串陷阱 7510"),
    ("把参数 4320 备份一下", None, "干扰拒判", "子串陷阱 4320"),
    ("查一下主轴库存还剩几个", None, "干扰拒判", "单关键词不足阈值"),
    ("明天上午九点开班前会", None, "干扰拒判", "无关句"),
    ("上个月的维修工单帮我汇总一下", None, "干扰拒判", "工单查询"),
    ("X 轴的行程上限参数是多少", None, "干扰拒判", "参数查询"),
]


# ============ 套件 B：RAG 检索评测集 ============
# (查询, 期望文档, 锚点词, 说明)
B_CASES = [
    ("431 报警是什么原因", "manual_alarm_codes.txt", "伺服过载", "过载报警"),
    ("主轴过热怎么排查", "manual_alarm_codes.txt", "冷却", "现象查原因→手册"),
    ("换刀失败一般是什么原因", "manual_alarm_codes.txt", "气源", "换刀手册"),
    ("刀架转位不到位怎么办", "manual_alarm_codes.txt", "发信盘", "刀架手册"),
    ("卡盘夹紧异常怎么处理", "manual_alarm_codes.txt", "液压", "卡盘手册"),
    ("气源压力低是什么原因", "manual_alarm_codes.txt", "三联件", "气源手册"),
    ("冷却液喷淋压力不足", "manual_alarm_codes.txt", "喷嘴", "冷却手册"),
    ("进给轴异响爬行怎么处理", "manual_alarm_codes.txt", "导轨", "异响手册"),
    ("尺寸漂移没有报警怎么查", "manual_alarm_codes.txt", "补偿", "漂移手册"),
    ("电气检查前要注意什么安全", "manual_alarm_codes.txt", "验电", "安全规范"),
    ("修改参数前要注意什么", ("manual_alarm_codes.txt", "maintenance_general.txt"), "备份", "两本规范均正确答案"),
    ("上次润滑泵坏了是怎么修的", "repair_history.txt", "润滑泵", "润滑泵案例"),
    ("编码器线缆破损那次的维修记录", "repair_history.txt", "编码器", "线缆案例"),
    ("主轴过热滤网堵塞那次怎么解决的", "repair_history.txt", "滤网", "案例意图词（已知短板）"),
    ("上午气压不足间歇失效的记录", "repair_history.txt", "空压机", "气源案例"),
    ("冷却泵叶轮被切屑缠绕", "manual_alarm_codes.txt", "叶轮", "现象查原因→手册"),
    ("卡盘液压油不足那次维修", "repair_history.txt", "液压油", "案例意图词（已知短板）"),
    ("热变形漂移的维修案例", "repair_history.txt", "预热", "案例意图词（已知短板）"),
    ("丝杠支撑轴承磨损更换记录", "repair_history.txt", "轴承", "丝杠轴承案例"),
    ("主轴掉刀警告怎么回事", "manual_alarm_codes_ext.txt", "碟形弹簧", "原因问询→扩展手册"),
    ("刀架离合器磨损的维修记录", "repair_history.txt", "离合器", "离合器案例"),
    ("每天开机前要点检哪些项目", "vmc850_maintenance.txt", "润滑", "每日点检"),
    ("每周点检内容有哪些", "vmc850_maintenance.txt", "刮屑板", "每周点检"),
    ("主轴端面跳动的标准是多少", ("vmc850_maintenance.txt", "maintenance_general.txt"), "0.005", "两本规范均含基准"),
    ("切削液多久更换一次", "vmc850_maintenance.txt", "更换", "切削液更换"),
    ("电柜滤网怎么保养", "vmc850_maintenance.txt", "滤网", "滤网保养"),
    # 扩展语料（v1.20 新增文件覆盖）
    ("编码器通讯异常是什么原因", "manual_alarm_codes_ext.txt", "屏蔽", "编码器手册"),
    ("电柜过热怎么处理", "manual_alarm_codes_ext.txt", "风扇", "电柜手册"),
    ("排屑器过载怎么处理", "manual_alarm_codes_ext.txt", "链板", "排屑手册"),
    ("数据丢失了怎么恢复", "manual_alarm_codes_ext.txt", "电池", "数据手册"),
    ("安全门连锁失效怎么修", "manual_alarm_codes_ext.txt", "门锁", "连锁手册"),
    ("系统电池多久换一次", "maintenance_general.txt", "电池", "电池更换"),
    ("反向间隙基准多久对比一次", "maintenance_general.txt", "反向间隙", "精度基准"),
    ("拖链线缆磨损那次怎么处理", "repair_history_ext.txt", "拖链", "新案例"),
    ("对刀仪测量不准的维修记录", "repair_history_ext.txt", "测头", "对刀案例"),
]


# ============ 套件 C：确定性链路端到端 ============

def run_suite_c(kg: FaultTree, latencies: dict):
    """匹配→成本门控排序→FSM 防跳步全周期。返回 (明细, 指标)。"""
    detail = []
    m = {
        "scenarios": 0, "match_ok": 0, "rank_cost_gate_violation": 0,
        "rank_nonempty": 0, "steps_complete": 0, "fsm_full_pass": 0,
        "anti_jump_block": 0, "anti_jump_tried": 0,
        "high_risk_block": 0, "high_risk_tried": 0, "finished_ok": 0,
        "total_causes": 0, "total_steps": 0,
    }
    # 每个故障一个代表性场景：报警码查询（有的话）或现象查询
    scenario_query = {}
    for q, expect, cat, note in A_CASES:
        if expect and cat in ("报警码", "现象口语") and expect not in scenario_query:
            scenario_query[expect] = q
    for fid, fault in kg.faults.items():
        m["scenarios"] += 1
        row = {"fault": fid, "name": fault["name"]}
        q = scenario_query.get(fid, fault["phenomenon"])
        row["query"] = q

        t0 = time.perf_counter()
        hit = kg.match_fault(q)
        latencies["match_ms"].append((time.perf_counter() - t0) * 1000)
        row["match_ok"] = hit is not None and hit["id"] == fid
        m["match_ok"] += row["match_ok"]

        t0 = time.perf_counter()
        causes = kg.ranked_causes(fid)
        latencies["rank_ms"].append((time.perf_counter() - t0) * 1000)
        m["rank_nonempty"] += bool(causes)
        m["total_causes"] += len(causes)
        # 成本门控铁律：排序后成本档位必须单调不减（低→中→高）
        order = {"低": 0, "中": 1, "高": 2}
        costs = [order.get(c["cost"], 9) for c in causes]
        row["cost_gate_ok"] = costs == sorted(costs)
        m["rank_cost_gate_violation"] += not row["cost_gate_ok"]
        row["all_steps_ready"] = all(c["check_steps"] for c in causes)
        m["steps_complete"] += row["all_steps_ready"]
        row["causes"] = len(causes)

        # FSM 全周期（用图谱静态诱因构造，绕开学习态差异）
        if causes:
            top = {k: v for k, v in causes[0].items()
                   if k in ("id", "name", "check_steps", "risk", "risk_note", "parts", "cost")}
            fsm = build_from_cause(fid, top, device=fault.get("device", ""), cause_id=top.get("id", ""))
            m["total_steps"] += fsm.total
            row["fsm_steps"] = fsm.total

            # 防跳步：试图直接 confirm 最后一步，必须被拒绝
            m["anti_jump_tried"] += 1
            r = fsm.confirm(fsm.total, note="跳步测试")
            blocked = r["kind"] not in ("ok", "finished")
            m["anti_jump_block"] += blocked
            row["anti_jump_blocked"] = blocked

            # 高危拦截：含高危词的步骤必须不可 skip
            row["high_risk_hit"] = False
            fsm2 = build_from_cause(fid, top, device=fault.get("device", ""), cause_id=top.get("id", ""))
            for i in range(1, fsm2.total + 1):
                st = fsm2.get(i)
                if st and is_high_risk(st.get("text", "")):
                    row["high_risk_hit"] = True
                    m["high_risk_tried"] += 1
                    r = fsm2.skip(i, reason="高危跳步测试")
                    m["high_risk_block"] += r["kind"] in ("skip_blocked", "high_risk_blocked")
                    break

            # 顺序确认全部步骤 → finished
            fsm3 = build_from_cause(fid, top, device=fault.get("device", ""), cause_id=top.get("id", ""))
            all_ok = True
            for _ in range(fsm3.total):
                r = fsm3.confirm(None, note="正常确认")
                if r["kind"] not in ("ok", "finished"):
                    all_ok = False
                    break
            m["finished_ok"] += all_ok and fsm3.confirm(None)["kind"] == "finished"
            row["fsm_full_pass"] = all_ok
            m["fsm_full_pass"] += all_ok
        detail.append(row)
    return detail, m


def pct(n: int, d: int) -> float | None:
    return round(100 * n / d, 1) if d else None


def run_suite_a(kg: FaultTree):
    rows, tlat = [], []
    for q, expect, cat, note in A_CASES:
        t0 = time.perf_counter()
        hit = kg.match_fault(q)
        tlat.append((time.perf_counter() - t0) * 1000)
        got = hit["id"] if hit else None
        ok = got in expect if isinstance(expect, (list, tuple)) else got == expect
        rows.append({"query": q, "expect": list(expect) if isinstance(expect, (list, tuple)) else expect,
                     "got": got, "ok": ok, "cat": cat, "note": note})
    cats = {}
    for c in ("报警码", "现象口语", "变体表述", "干扰拒判"):
        sub = [r for r in rows if r["cat"] == c]
        neg = c == "干扰拒判"
        cats[c] = {"total": len(sub),
                   "pass": sum(1 for r in sub if (r["got"] is None) == neg and (r["ok"] if not neg else True)),
                   "pass_rate": None}
        cats[c]["pass_rate"] = pct(cats[c]["pass"], len(sub))
    pos = [r for r in rows if r["expect"]]
    metrics = {
        "total": len(rows),
        "top1_accuracy": pct(sum(r["ok"] for r in pos), len(pos)),
        "negative_reject_rate": cats["干扰拒判"]["pass_rate"],
        "by_category": cats,
        "avg_latency_ms": round(sum(tlat) / len(tlat), 2),
        "max_latency_ms": round(max(tlat), 2),
        "failures": [r for r in rows if not r["ok"]],
    }
    return rows, metrics


def run_suite_b(ret: BM25Retriever):
    rows, tlat = [], []
    for q, doc, anchor, note in B_CASES:
        expect = (doc,) if isinstance(doc, str) else tuple(doc)
        t0 = time.perf_counter()
        hits = ret.search(q, top_k=3)
        tlat.append((time.perf_counter() - t0) * 1000)
        docs3 = [h["doc"] for h in hits]
        top1 = hits[0]["text"] if hits else ""
        rows.append({"query": q, "expect_doc": list(expect), "got_docs": docs3,
                     "recall1": bool(docs3) and docs3[0] in expect,
                     "recall3": any(d in expect for d in docs3),
                     "anchor_top1": anchor in top1,
                     "anchor_top3": any(anchor in h["text"] for h in hits),
                     "note": note})
    metrics = {
        "total": len(rows),
        "doc_recall_at_1": pct(sum(r["recall1"] for r in rows), len(rows)),
        "doc_recall_at_3": pct(sum(r["recall3"] for r in rows), len(rows)),
        "anchor_hit_rate_top1": pct(sum(r["anchor_top1"] for r in rows), len(rows)),
        "anchor_hit_rate_top3": pct(sum(r["anchor_top3"] for r in rows), len(rows)),
        "avg_latency_ms": round(sum(tlat) / len(tlat), 2),
        "recall1_misses": [r for r in rows if not r["recall1"]],
        "failures": [r for r in rows if not r["recall3"] or not r["anchor_top3"]],
    }
    return rows, metrics


def main():
    suites = [a.upper() for a in sys.argv[1:]] or ["A", "B", "C"]
    kg = FaultTree()
    lat = {"match_ms": [], "rank_ms": []}
    result = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
              "kg_scale": {"faults": len(kg.faults), "causes": len(kg.causes), "parts": len(kg.parts)}}

    if "A" in suites:
        rows, m = run_suite_a(kg)
        result["fault_match"] = {"metrics": m, "cases": rows}
        print(f"[A 故障匹配] 共{m['total']}题  Top-1命中 {m['top1_accuracy']}%  "
              f"拒判正确 {m['negative_reject_rate']}%  平均 {m['avg_latency_ms']}ms")
        for c, v in m["by_category"].items():
            print(f"    {c}: {v['pass']}/{v['total']} = {v['pass_rate']}%")
        for f in m["failures"]:
            print(f"    ✗ [{f['cat']}] {f['query'][:24]}… 期望 {f['expect']} 实得 {f['got']}")

    if "B" in suites:
        ret = BM25Retriever()
        rows, m = run_suite_b(ret)
        result["rag_retrieval"] = {"metrics": m, "cases": rows}
        print(f"[B RAG检索] 共{m['total']}题  Recall@1 {m['doc_recall_at_1']}%  "
              f"Recall@3 {m['doc_recall_at_3']}%  锚点Top3 {m['anchor_hit_rate_top3']}%  平均 {m['avg_latency_ms']}ms")
        for f in m["failures"]:
            print(f"    ✗ {f['query'][:24]}… 期望 {f['expect_doc']} 实得 {f['got_docs']}")

    if "C" in suites:
        detail, m = run_suite_c(kg, lat)
        m["avg_match_ms"] = round(sum(lat["match_ms"]) / len(lat["match_ms"]), 2)
        m["avg_rank_ms"] = round(sum(lat["rank_ms"]) / len(lat["rank_ms"]), 2)
        m["avg_causes_per_fault"] = round(m["total_causes"] / m["scenarios"], 1)
        m["avg_steps_per_cause"] = round(m["total_steps"] / max(m["total_causes"], 1), 1)
        result["pipeline_e2e"] = {"metrics": m, "detail": detail}
        print(f"[C 端到端链路] {m['scenarios']}场景  匹配 {pct(m['match_ok'], m['scenarios'])}%  "
              f"成本门控违例 {m['rank_cost_gate_violation']}  FSM全周期 {pct(m['fsm_full_pass'], m['scenarios'])}%  "
              f"防跳步拦截 {pct(m['anti_jump_block'], m['anti_jump_tried'])}%  高危拦截 {pct(m['high_risk_block'], m['high_risk_tried'])}%")

    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已写入 {RESULT_FILE.name}")


if __name__ == "__main__":
    main()
