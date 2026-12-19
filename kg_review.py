# -*- coding: utf-8 -*-
"""知识回流审核台：把"待审核队列"里的维修案例并入故障树图谱。

闭环最后一环：维修入库 -> pending_kg_review.jsonl -> AI 预审核生成结构化草案
->（管理员确认，可按草案字段修订）-> 图谱新知识。

用法：
    python kg_review.py list                 # 查看待审核案例
    python kg_review.py approve <record_id>  # 审核通过，并入图谱
    python kg_review.py discard <record_id>  # 驳回（不并入图谱）
    python kg_review.py demo                 # 演示模式：自动审核第一条演示案例
"""
import json
import os
import re
import secrets
import sys
import threading
from datetime import datetime
from pathlib import Path
from time import time

sys.path.insert(0, str(Path(__file__).parent))

from kg.graph import FaultTree, next_seq_id  # noqa: E402
import store  # noqa: E402
from tools import PENDING_REVIEW  # noqa: E402

VERSIONS_FILE = PENDING_REVIEW.parent / "kg_versions.json"   # 版本日志，与图谱管理页共用

STATUS_PENDING = "待人工审核后并入故障树图谱"
STATUS_MERGED = "已审核通过并入图谱"
STATUS_REINFORCED = "已复现强化贝叶斯后验（未重复建节点）"
STATUS_DRAFTING = "AI 正在抽取图谱草案，待人工审核后并入故障树图谱"
STATUS_DRAFT_FAILED = "AI 草案生成失败，待人工审核后并入故障树图谱"

_QUEUE_LOCK = threading.Lock()   # 队列文件读写互斥（后台草案线程 vs 管理员操作）
_VERSIONS_LOCK = threading.RLock()  # 版本日志文件互斥锁（与后台管理页共用）
DRAFT_STALE_SEC = 120            # 抽取中超过该时长视为线程已死（容器休眠/重启残留）
AUTO_MERGE_CONF = "高"           # 置信度达到该档且无冲突的案例自动入库，中低置信转人工


def _stamp(it: dict) -> None:
    """状态变更时间戳，用于识别卡死的抽取任务。"""
    it["updated_at"] = round(time(), 1)


def _is_stale(it: dict) -> bool:
    if "正在抽取" not in (it.get("status") or ""):
        return False
    try:
        return time() - float(it.get("updated_at", 0)) > DRAFT_STALE_SEC
    except (TypeError, ValueError):
        return True   # 无时间戳的旧数据一律视为残留


def _read_queue() -> list[dict]:
    return store.list_pending_reviews()


def _write_queue(items: list[dict]):
    store.replace_pending_reviews(items)


def enqueue_review(item: dict) -> bool:
    """线程安全入队（SQLite 事务 + record_id 去重）。"""
    with _QUEUE_LOCK:
        return store.add_pending_review(item)


def delete_review(record_id: str) -> bool:
    """线程安全删除队列记录。"""
    with _QUEUE_LOCK:
        return store.delete_pending_review(record_id)


def list_pending() -> str:
    items = [it for it in _read_queue() if it.get("status") == STATUS_PENDING]
    if not items:
        return "待审核队列为空。"
    lines = [f"共 {len(items)} 条待审核："]
    for it in items:
        lines.append(
            f"- [{it['record_id']}] {it['device']}｜{it['fault']}\n"
            f"  根因：{it['root_cause']}\n"
            f"  处置：{it['action']}"
        )
    return "\n".join(lines)


def _set_status(record_id: str, status: str) -> bool:
    with _QUEUE_LOCK:
        items = _read_queue()
        hit = False
        for it in items:
            if it["record_id"] == record_id:
                it["status"] = status
                _stamp(it)
                hit = True
        if hit:
            _write_queue(items)
        return hit


# ---------- AI 预审核：结构化草案抽取 ----------

DRAFT_SYSTEM = """你是数控机床维保知识工程师。任务：把一条现场维修记录抽取为故障树知识图谱的结构化草案（AI 预审核），供管理员确认后并入图谱。
规则：
1. 只依据维修记录内容抽取，不编造未提及的信息；记录未提及的字段取最保守的值。
2. 目标故障：优先从【已有故障】中按设备型号与故障类型选择 fault_id 并入；确实都不匹配才选 "NEW"，并给出 fault_name。
3. check_steps 是给维修师傅的操作步骤：由简到繁、每步一个动作、说车间师傅能听懂的话，必须从处置动作整理而来，不得虚构检测手段。
4. prob 是该诱因引发该故障的先验概率（0~1 小数），按处置动作与故障现象的对应强度保守估计。
5. confidence 判定标准：高 = 设备、故障现象、根因、处置动作四要素齐全且处置与故障对应明确；中 = 有要素缺失或处置描述模糊；低 = 信息严重不足、无法形成可复核的案例。
只输出 JSON，不要输出其他文字。"""


def _client():
    from openai import OpenAI
    from agent import _load_api_key
    key = _load_api_key()
    if not key:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法生成 AI 草案")
    return OpenAI(api_key=key, base_url="https://api.deepseek.com")


def _extract_json(text: str) -> dict:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return json.loads(t)


def build_draft(record: dict, parsed: dict | None = None) -> dict:
    """两层抽取：规则解析 grounding + 大模型结构化 + 规则纠偏与归一化校验。"""
    from case_parse import maybe_correct_fault, parse_case, rule_tags  # noqa: PLC0415 延迟导入防循环依赖
    kg = FaultTree()
    parsed = parsed or parse_case(record, kg)
    overview = "；".join(
        f"{f['id']}（{f['name']}，报警码 {'/'.join(f['alarm_codes'])}）"
        for f in kg.list_faults()
    )
    guess = parsed.get("fault_guess")
    user = (
        f"【维修记录】\n设备：{record.get('device', '')}\n"
        f"故障描述：{record.get('fault', '')}\n"
        f"根因：{record.get('root_cause', '')}\n"
        f"处置动作：{record.get('action', '')}\n\n"
        f"【规则解析参考】（由程序从原文提取，可信度高，优先采用）\n"
        f"- 识别到报警码：{'、'.join(parsed.get('alarm_codes') or []) or '无'}\n"
        f"- 报警码命中已有故障：{'、'.join(h['fault_id'] + '/' + h['code'] for h in parsed.get('code_hits') or []) or '无'}\n"
        f"- 图谱现象匹配猜测：{guess['id'] + ' ' + guess['name'] if guess else '无'}\n"
        f"- 已恢复正常：{'是' if parsed.get('recovered') else '否'}\n"
        f"- 处置动作句：{'；'.join(parsed.get('actions') or []) or '无'}\n\n"
        f"【已有故障】\n{overview}\n\n"
        "请输出 JSON，字段：fault_id（已有故障ID 或 NEW；若规则解析已命中已有故障且与记录相符，必须选该故障）、"
        "fault_name（仅 NEW 时）、alarm_codes（字符串数组）、cause_name、check_steps（字符串数组）、"
        "cost（低/中/高）、risk（低/中/高）、prob（0~1 小数）、tags（内容标签字符串数组，如润滑/气动/机械，2~4 个）、"
        "confidence（高/中/低）"
    )
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            resp = _client().chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": DRAFT_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0,
                response_format={"type": "json_object"},
                timeout=60,
            )
            data = _extract_json(resp.choices[0].message.content)
            break
        except Exception as e:  # noqa: BLE001 - 网络/解析失败统一重试一次
            last_err = e
    else:
        raise RuntimeError(f"草案抽取失败：{last_err}")

    # ---- 字段归一化（模型输出不可直接信任） ----
    d: dict = data if isinstance(data, dict) else {}
    fid = str(d.get("fault_id") or "NEW").strip()
    d["fault_id"] = fid if (fid != "NEW" and fid in kg.faults) else "NEW"
    if d["fault_id"] == "NEW":
        d["fault_name"] = str(d.get("fault_name") or record.get("fault") or "").strip()[:30] or "回流新故障"
    d["alarm_codes"] = list(dict.fromkeys(str(c).strip()[:20] for c in (d.get("alarm_codes") or []) if str(c).strip()))[:10]
    d["cause_name"] = str(d.get("cause_name") or record.get("root_cause") or "").strip()[:60] or "现场处置案例"
    steps = [str(s).strip()[:120] for s in (d.get("check_steps") or []) if str(s).strip()][:8]
    d["check_steps"] = steps or [record.get("action", "") or "按现场处置记录执行"]
    d["cost"] = d.get("cost") if d.get("cost") in ("低", "中", "高") else "中"
    d["risk"] = d.get("risk") if d.get("risk") in ("低", "中", "高") else "中"
    try:
        d["prob"] = round(max(0.02, min(0.8, float(d.get("prob", 0.1)))), 2)
    except (TypeError, ValueError):
        d["prob"] = 0.10
    d["tags"] = [str(t).strip()[:20] for t in (d.get("tags") or []) if str(t).strip()][:6]
    d["confidence"] = d.get("confidence") if d.get("confidence") in ("高", "中", "低") else "中"
    # ---- 规则纠偏：LLM 判 NEW 但报警码强匹配到已有故障 → 改判并入（工业现场报警码是强证据） ----
    maybe_correct_fault(d, parsed)
    # ---- 标签合并：规则标签（来源/设备/报警码/已验证） + LLM 内容标签 ----
    merged = list(dict.fromkeys(rule_tags(parsed) + d["tags"]))
    d["tags"] = merged[:10]
    return d


def ensure_draft(record_id: str, force: bool = False, auto_reinforce: bool = False) -> dict | None:
    """为回流案例生成 AI 草案（已有草案且非强制时直接返回）。失败置失败状态，不抛出。"""
    with _QUEUE_LOCK:
        items = _read_queue()
        target = next((it for it in items if it["record_id"] == record_id), None)
        if target is None or target.get("status") in (STATUS_MERGED, STATUS_REINFORCED):
            return target
        if target.get("draft") and not force:
            return target
        if not force and target.get("status") == STATUS_DRAFTING and not _is_stale(target):
            return target   # 另一个线程正在抽取，不重复发起
        target["status"] = STATUS_DRAFTING
        _stamp(target)
        _write_queue(items)
    try:
        try:
            from case_parse import parse_case, summarize  # noqa: PLC0415
            parsed = parse_case(target, FaultTree())
            with _QUEUE_LOCK:   # 解析留痕：重读队列写入，避免覆盖并发新增记录
                fresh = _read_queue()
                for it in fresh:
                    if it["record_id"] == target["record_id"]:
                        it["parse_summary"] = summarize(parsed)
                _write_queue(fresh)
        except Exception:  # noqa: BLE001 - 解析失败不阻塞草案，退化为无 grounding
            parsed = None
        draft = build_draft(target, parsed)
    except Exception as e:  # noqa: BLE001 - 草案失败降级为人工审核，不阻塞闭环
        with _QUEUE_LOCK:
            items = _read_queue()
            for it in items:
                if it["record_id"] == record_id:
                    it["status"] = STATUS_DRAFT_FAILED
                    it["draft_error"] = str(e)[:200]
                    _stamp(it)
            _write_queue(items)
        return next((it for it in _read_queue() if it["record_id"] == record_id), None)
    with _QUEUE_LOCK:
        items = _read_queue()
        for it in items:
            if it["record_id"] == record_id:
                it["draft"] = draft
                it["draft_status"] = "done"
                it.pop("draft_error", None)
                it["status"] = STATUS_PENDING
                _stamp(it)
        _write_queue(items)

    # AI 自动入库：高置信度且无冲突 → 直接并入；精确复现且开启 auto_reinforce → 强化贝叶斯；其余冲突或中低置信转人工
    if draft.get("confidence") == AUTO_MERGE_CONF:
        detail = _find_conflict_detail(FaultTree(), draft)
        if detail:
            with _QUEUE_LOCK:
                items = _read_queue()
                for it in items:
                    if it["record_id"] == record_id:
                        it["auto_note"] = detail["message"]
                        if detail.get("kind") == "exact_cause":
                            it["matched_fault_id"] = detail["fault_id"]
                            it["matched_cause_id"] = detail["cause_id"]
                        _stamp(it)
                _write_queue(items)
            if auto_reinforce and detail.get("kind") == "exact_cause":
                reinforce(record_id, detail["fault_id"], detail["cause_id"], auto=True)
                with _QUEUE_LOCK:
                    items = _read_queue()
                    for it in items:
                        if it["record_id"] == record_id:
                            it["auto_reinforced"] = True
                            _stamp(it)
                    _write_queue(items)
        else:
            approve(record_id, auto=True)
            with _QUEUE_LOCK:
                items = _read_queue()
                for it in items:
                    if it["record_id"] == record_id:
                        it["auto_merged"] = True
                        _stamp(it)
                _write_queue(items)

    return next((it for it in _read_queue() if it["record_id"] == record_id), None)


def _log_version(ver: str, record_id: str, auto: bool) -> None:
    """审核并入后原子追加版本日志（与图谱管理页手工编辑共用同一份日志与互斥锁）。"""
    try:
        with _VERSIONS_LOCK:
            log = []
            if VERSIONS_FILE.exists():
                log = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
            log.insert(0, {
                "version": ver,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "action": f"知识回流并入 {record_id}（{'AI 高置信自动入库' if auto else '人工审核通过'}）",
            })
            VERSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = VERSIONS_FILE.with_name(f"{VERSIONS_FILE.name}.{secrets.token_hex(4)}.tmp")
            tmp.write_text(json.dumps(log[:50], ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, VERSIONS_FILE)
    except Exception:  # noqa: BLE001 - 日志失败不影响并入主流程
        pass


def _norm_name(s: str) -> str:
    """名称归一化（去空格）用于重复/冲突比对。"""
    return (s or "").replace(" ", "").strip()


def _bigram_jaccard(a: str, b: str) -> float:
    """中文诱因名称字符二元组相似度，用于检测高度相似但措辞略异的重复诱因。"""
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if len(na) < 2 or len(nb) < 2:
        return 0.0
    sa = {na[i:i + 2] for i in range(len(na) - 1)}
    sb = {nb[i:i + 2] for i in range(len(nb) - 1)}
    return len(sa & sb) / max(len(sa | sb), 1)


def _find_conflict_detail(kg: FaultTree, draft: dict) -> dict | None:
    """查重并返回结构化结果（区分精确同名 exact_cause 与高度相似 similar_cause）。"""
    fid = draft.get("fault_id")
    if fid == "NEW":
        fname = _norm_name(draft.get("fault_name"))
        for f in kg.faults.values():
            if _norm_name(f.get("name")) == fname:
                return {
                    "kind": "exact_fault",
                    "message": f"图谱中已存在同名故障「{draft.get('fault_name')}」，疑似重复案例",
                }
        return None
    if fid not in kg.faults:
        return None
    cname = _norm_name(draft.get("cause_name"))
    for cid in kg.faults[fid].get("causes", []):
        existing = kg.causes.get(cid, {}).get("name", "")
        if _norm_name(existing) == cname:
            return {
                "kind": "exact_cause",
                "fault_id": fid,
                "cause_id": cid,
                "existing_name": existing,
                "message": f"故障 {fid} 下已存在同名诱因「{draft.get('cause_name')}」，疑似重复案例（可复现强化贝叶斯后验）",
            }
    for cid in kg.faults[fid].get("causes", []):
        existing = kg.causes.get(cid, {}).get("name", "")
        if _bigram_jaccard(existing, cname) >= 0.65:
            return {
                "kind": "similar_cause",
                "fault_id": fid,
                "cause_id": cid,
                "existing_name": existing,
                "message": f"故障 {fid} 下存在高度相似诱因「{existing}」，疑似重复案例，请人工核对",
            }
    return None


def _check_conflict(kg: FaultTree, draft: dict) -> str | None:
    """兼容封装：返回冲突提示文本（无冲突返回 None）。"""
    detail = _find_conflict_detail(kg, draft)
    return detail["message"] if detail else None


def _save_kg(kg: FaultTree, action: str) -> None:
    try:
        kg.save(action=action)
    except TypeError:
        kg.save()


def _sync_rag_case(record_id: str, record: dict, fault_name: str, cause_name: str, steps: list[str]) -> None:
    """将审核并入/复现强化的维修案例同步写入动态 RAG 语料表。"""
    try:
        device = record.get("device") or "未指定设备"
        step_str = "；".join(steps) if steps else (record.get("action") or "")
        body = (
            f"【回流案例·{device}·{fault_name}】\n"
            f"记录编号：{record_id}；设备：{device}；故障现象：{record.get('fault', '')}；"
            f"确认根因：{cause_name}；处置步骤：{step_str}"
        )
        store.add_rag_doc(record_id, "reflow_cases.txt", body)
    except Exception:  # noqa: BLE001 - 同步语料失败不阻塞审核主流程
        pass


def _tags_for_merge(kg: FaultTree, fid: str, cid: str, draft: dict, record: dict, auto: bool) -> list[str]:
    """入库自动打标签：规则标签 + LLM 内容标签去重合并，写入诱因节点；高频复发同步标注故障节点。"""
    cause = kg.causes.get(cid)
    if cause is None:
        return []
    tags = list(draft.get("tags") or [])
    device = str(record.get("device") or "").strip()
    if device and device != "未指定设备":
        tags.append(device)
    tags.append("现场回流")
    if auto:
        tags.append("AI自动入库")
    conf = draft.get("confidence")
    if conf:
        tags.append(f"{conf}置信")
    fault = kg.faults.get(fid) or {}
    reflow_n = sum(1 for c in fault.get("causes", [])
                   if "回流" in str(kg.causes.get(c, {}).get("risk_note", "")))
    if reflow_n >= 2:
        tags.append("高频复发")
        ftags = fault.setdefault("tags", [])
        if "高频复发" not in ftags:
            ftags.append("高频复发")
    cause["tags"] = list(dict.fromkeys(str(t).strip()[:20] for t in tags if str(t).strip()))[:10]
    return cause["tags"]


def approve(record_id: str, fault_id: str | None = None, auto: bool = False) -> str:
    """审核通过：优先按 AI 草案并入（目标故障/诱因/步骤/成本/风险/概率），无草案按原逻辑降级。"""
    items = _read_queue()
    target = next((it for it in items if it["record_id"] == record_id), None)
    if not target:
        return f"未找到记录 {record_id}，请先 python kg_review.py list 查看。"
    if target.get("status") == STATUS_MERGED:
        return f"记录 {record_id} 已并入图谱，无需重复审核。"

    draft = target.get("draft") or {}
    kg = FaultTree()
    fid = (fault_id or draft.get("fault_id") or "F_SERVO_OVERLOAD").strip()
    if fid == "NEW":
        new_fid = next_seq_id("F_REFLOW_", kg.faults.keys())
        fid = kg.add_fault(
            new_fid,
            name=draft.get("fault_name") or target["fault"],
            device=target.get("device", ""),
            alarm_codes=draft.get("alarm_codes") or [],
            phenomenon=target.get("fault", ""),
            risk_note=f"AI 预审核草案，置信度 {draft.get('confidence', '中')}",
            source=record_id,
        )
    if fid not in kg.faults:
        fid = "F_SERVO_OVERLOAD"   # 草案目标故障已被删除等异常时兜底
    steps = draft.get("check_steps") or [
        s.strip() for s in target["action"].replace("；", "；\n").split("\n") if s.strip()
    ]
    cause_name = draft.get("cause_name") or target["root_cause"]
    find_fn = getattr(kg, "find_cause_by_name", None)
    existed_cid = find_fn(fid, cause_name) if callable(find_fn) else None
    cid = kg.add_cause(
        fid,
        name=cause_name,
        check_steps=steps,
        cost=draft.get("cost", "中"),
        risk=draft.get("risk", "中"),
        prob=float(draft.get("prob") or 0.10),
        source=record_id,
    )
    # 贝叶斯策略自学习：本次维修确认了真实根因 → 更新该故障下所有候选诱因的统计
    learned = kg.observe_outcome(fid, cid, record_id)
    # 入库自动打标签：来源/设备/报警码/置信度/高频复发 + AI 内容标签
    tags = _tags_for_merge(kg, fid, cid, draft, target, auto)
    _save_kg(kg, f"知识回流并入 {record_id}（{'AI自动' if auto else '人工审核'}）")
    ver = FaultTree().data["meta"]["version"]
    _log_version(ver, record_id, auto)
    _set_status(record_id, STATUS_MERGED)
    fault_name = (kg.faults.get(fid) or {}).get("name", fid)
    if getattr(kg.__class__, "__module__", "") == "kg.graph":
        _sync_rag_case(record_id, target, fault_name, cause_name, steps)
    extra = f"，AI 草案置信度 {draft.get('confidence', '中')}" if draft else ""
    reuse_note = "（复现已有诱因，未重复建节点）" if existed_cid else ""
    learn_note = ""
    if learned:
        after = FaultTree()
        row = next((r for r in after.ranking_delta(fid) if r["id"] == cid), None)
        if row:
            learn_note = (
                f"\n排查策略已自适应：该诱因先验 {row['prior']:.2f} → 后验 {row['posterior']:.2f}，"
                f"当前在 {fid} 的排查链路中列第 {row['rank_now']} 位"
                f"（原先验排序第 {row['rank_prior']} 位）。"
            )
    return (
        f"已并入图谱：{record_id} -> {fid} / {cid}{reuse_note}{extra}\n"
        f"图谱版本升至 {ver}，"
        f"该故障的诱因排查链路已实时更新。{learn_note}"
        + (f"\n入库标签：{'、'.join(tags)}" if tags else "")
    )


def reinforce(record_id: str, fault_id: str | None = None,
              cause_id: str | None = None, auto: bool = False) -> str:
    """复现已有诱因：不重复新建节点，直接累加贝叶斯 hits 强化排查排序并同步 RAG 案例。"""
    items = _read_queue()
    target = next((it for it in items if it["record_id"] == record_id), None)
    if not target:
        return f"未找到记录 {record_id}。"
    if target.get("status") in (STATUS_MERGED, STATUS_REINFORCED):
        return f"记录 {record_id} 已处理完成，无需重复操作。"
    draft = target.get("draft") or {}
    kg = FaultTree()
    fid = (fault_id or target.get("matched_fault_id") or draft.get("fault_id") or "").strip()
    if not fid or fid not in kg.faults:
        return f"未定位到有效故障节点，无法复现强化：{record_id}"
    cid = (cause_id or target.get("matched_cause_id") or "").strip()
    if not cid or cid not in kg.faults[fid].get("causes", []):
        cname = draft.get("cause_name") or target.get("root_cause", "")
        cid = kg.find_cause_by_name(fid, cname) or ""
    if not cid:
        return f"故障 {fid} 下未找到匹配的已有诱因，请改用审核并入（approve）。"
    if not kg.observe_outcome(fid, cid, record_id):
        return f"贝叶斯观测更新失败：{fid} / {cid}"
    _save_kg(kg, f"复现强化 {record_id} -> {fid}/{cid}（{'AI自动' if auto else '人工确认'}）")
    ver = kg.data["meta"]["version"]
    _log_version(ver, f"{record_id}(复现强化)", auto)
    _set_status(record_id, STATUS_REINFORCED)
    cause_name = kg.causes.get(cid, {}).get("name", cid)
    fault_name = kg.faults[fid].get("name", fid)
    steps = draft.get("check_steps") or kg.causes.get(cid, {}).get("check_steps") or []
    if getattr(kg.__class__, "__module__", "") == "kg.graph":
        _sync_rag_case(record_id, target, fault_name, cause_name, steps)
    row = next((r for r in FaultTree().ranking_delta(fid) if r["id"] == cid), None)
    learn_note = ""
    if row:
        learn_note = (
            f"\n排查策略已强化：先验 {row['prior']:.2f} → 后验 {row['posterior']:.2f}，"
            f"当前在 {fid} 中列第 {row['rank_now']} 位（原先验第 {row['rank_prior']} 位）。"
        )
    return f"已复现强化已有诱因：{record_id} -> {fid} / {cid}（未重复建节点），图谱版本 v{ver}。{learn_note}"


def discard(record_id: str) -> str:
    if _set_status(record_id, "已驳回（不并入图谱）"):
        return f"已驳回 {record_id}，该案例保留在台账但不会进入图谱。"
    return f"未找到记录 {record_id}。"


def demo():
    """演示模式：把队列里第一条待审核案例自动审核通过，展示回流效果。"""
    pending = [it for it in _read_queue() if it.get("status") == STATUS_PENDING]
    if not pending:
        print("当前无待审核案例。可先在对话里报修并反馈'已修好'生成一条。")
        return
    it = pending[0]
    print("== 审核前：该故障的诱因链路 ==")
    kg = FaultTree()
    for i, c in enumerate(kg.ranked_causes("F_SERVO_OVERLOAD"), 1):
        print(f"{i}. {c['name']}｜成本{c['cost']}｜风险{c['risk']}")
    print(f"\n== 审核通过：{it['record_id']} ==")
    print(approve(it["record_id"]))
    print("\n== 审核后：诱因链路（自动加入由简到繁排序） ==")
    for i, c in enumerate(FaultTree().ranked_causes("F_SERVO_OVERLOAD"), 1):
        print(f"{i}. {c['name']}｜成本{c['cost']}｜风险{c['risk']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print(list_pending())
    elif cmd == "approve":
        print(approve(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    elif cmd == "discard":
        print(discard(sys.argv[2]))
    elif cmd == "demo":
        demo()
    else:
        print(__doc__)
