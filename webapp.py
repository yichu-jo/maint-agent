# -*- coding: utf-8 -*-
"""Maint-Agent Web 演示服务。

启动：python webapp.py  （浏览器打开 http://127.0.0.1:7860）
说明：单用户演示模式，会话状态保存在服务端进程内。
"""
import json
import os
import re
import secrets
import sys
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, redirect, request, send_from_directory, session

sys.path.insert(0, str(Path(__file__).parent))

from agent import MaintAgent  # noqa: E402
from kg_review import _read_queue, _write_queue, approve  # noqa: E402
from tools import DATA_DIR, WORKORDER_DIR, predict_maintenance  # noqa: E402

app = Flask(__name__, static_folder="static")
STATE_DIR = Path(__file__).parent / "data"
CONV_PARTS_LOG = DATA_DIR / "conversation_parts.json"   # 对话关联备件记录（自动同步）
_agent: MaintAgent | None = None

# ---------- 访问口令（公网演示用） ----------
# 通过环境变量 MAINT_AGENT_PASS 修改口令；默认口令 maint2026
ACCESS_PASS = os.environ.get("MAINT_AGENT_PASS", "maint2026")
app.secret_key = secrets.token_hex(16)


@app.before_request
def access_gate():
    """评委通过口令进入演示；未通过时一律跳到登录页。"""
    if session.get("auth"):
        return None
    if request.endpoint == "login":
        return None
    return redirect("/login")


@app.get("/login")
def login():
    pw = request.args.get("pw") or ""
    if pw and pw == ACCESS_PASS:
        session["auth"] = True
        return redirect("/")
    return send_from_directory("static", "login.html")


def get_agent() -> MaintAgent:
    global _agent
    if _agent is None:
        _agent = MaintAgent()
    return _agent


# ---------- 页面 ----------

@app.get("/")
def index():
    return send_from_directory("static", "index.html")


# ---------- 对话 ----------

def _extract_device(text: str) -> str:
    m = re.search(r"VMC-?\s?(\d{3})", text)
    return f"VMC{m.group(1)}" if m else "未指定设备"


def _collect_part_names(agent: MaintAgent, fault_id: str | None) -> list[str]:
    """从故障树该故障全部诱因里收集涉及备件名（去重，最多 6 个）。"""
    if not fault_id:
        return []
    names: list[str] = []
    for cause in agent.kg.ranked_causes(fault_id):
        for pid in cause["parts"]:
            part = agent.kg.get_part(pid)
            if part and part["name"] not in names:
                names.append(part["name"])
    return names[:6]


def _create_workorder_record(device: str, fault_desc: str, suspect: str,
                             priority: str, parts_needed: list[str]) -> str:
    """对话自动同步生成工单（与工具版同格式，额外带来源标记）。"""
    WORKORDER_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    existing = list(WORKORDER_DIR.glob(f"WO-{today}-*.json"))
    wo_no = f"WO-{today}-{len(existing) + 1:03d}"
    order = {
        "工单号": wo_no,
        "创建时间": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "设备": device,
        "故障描述": fault_desc,
        "初步判断原因": suspect,
        "优先级": priority,
        "所需备件": parts_needed,
        "状态": "待处理",
        "来源": "对话自动同步",
    }
    (WORKORDER_DIR / f"{wo_no}.json").write_text(
        json.dumps(order, ensure_ascii=False, indent=2), encoding="utf-8")
    return wo_no


def _read_conv_parts() -> list[dict]:
    if not CONV_PARTS_LOG.exists():
        return []
    try:
        return json.loads(CONV_PARTS_LOG.read_text(encoding="utf-8"))["records"]
    except Exception:  # noqa: BLE001 - 文件损坏时按空处理，不阻塞演示
        return []


def _write_conv_parts(records: list[dict]):
    CONV_PARTS_LOG.write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")


def _sync_conversation(message: str, reply: str, agent: MaintAgent) -> dict:
    """把对话中的问题与解决方式同步到三个面板：维保工单 / 备件 / 知识回流。

    仅当对话命中故障树图谱时同步（统计类提问、确认收尾不产生噪声数据）。
    任一环节失败不影响对话本身。
    """
    try:
        # 只按用户原话匹配故障：把 LLM 回复拼进匹配文本会让回复中的
        # 行业词（如"尺寸""温度"）抢先命中其他故障的报警码，造成误归类
        fault = agent.kg.match_fault(message)
        if not fault:
            return {}
        causes = agent.kg.ranked_causes(fault["id"])
        suspect = causes[0]["name"] if causes else "待排查确认"
        parts = _collect_part_names(agent, fault["id"])
        device = _extract_device(message)
        if device == "未指定设备":
            device = fault.get("device") or "未指定设备"
        priority = "高" if fault.get("severity") == "高" else "中"

        # 1) 维保工单（模型本轮已用工具建单时不重复生成）
        wo_no = None
        if not any(t.startswith("create_workorder") for t in agent.trace):
            wo_no = _create_workorder_record(device, message[:60], suspect, priority, parts)

        # 2) 备件关联记录
        cp_id = f"CP-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        records = _read_conv_parts()
        records.append({
            "id": cp_id,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": device,
            "fault": message[:40],
            "wo_no": wo_no or "",
            "parts": parts,
        })
        _write_conv_parts(records)

        # 3) 知识回流待审核队列（与维修入库同格式，可被审核并入图谱）
        kg_id = f"K-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        with open(DATA_DIR / "pending_kg_review.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "record_id": kg_id, "device": device, "fault": message[:60],
                "root_cause": suspect, "action": reply[:200],
                "status": "待人工审核后并入故障树图谱", "source": "对话自动同步",
            }, ensure_ascii=False) + "\n")

        return {"wo_no": wo_no, "parts_log_id": cp_id, "kg_id": kg_id,
                "fault": fault["name"], "parts": parts}
    except Exception as e:  # noqa: BLE001 - 同步失败不影响对话
        return {"error": str(e)}


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True)
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "空消息"}), 400
    agent = get_agent()
    agent.trace.clear()
    try:
        reply = agent.chat(message)
    except Exception as e:  # noqa: BLE001 - 演示环境下把异常转成可读回复
        return jsonify({"error": f"调用失败：{e}"}), 500
    sync = _sync_conversation(message, reply, agent)
    return jsonify({"reply": reply, "trace": agent.trace, "sync": sync})


@app.post("/api/reset")
def reset():
    """清空会话历史，恢复初始状态（演示重跑用）。"""
    global _agent
    _agent = None
    return jsonify({"ok": True})


# ---------- 数据面板 ----------

@app.get("/api/kg")
def kg():
    """故障树全量数据，前端渲染图谱面板。"""
    return jsonify(get_agent().kg.data)


@app.get("/api/workorders")
def workorders():
    orders = []
    for path in sorted(WORKORDER_DIR.glob("WO-*.json"), reverse=True):
        orders.append(json.loads(path.read_text(encoding="utf-8")))
    return jsonify(orders)


@app.post("/api/workorders/delete")
def workorder_delete():
    """删除指定工单（演示数据可删减）。"""
    data = request.get_json(force=True)
    wo_no = (data.get("wo_no") or "").strip()
    if not re.fullmatch(r"WO-\d{8}-\d{3}", wo_no):
        return jsonify({"error": "工单号格式不正确"}), 400
    path = WORKORDER_DIR / f"{wo_no}.json"
    if path.exists():
        path.unlink()
        return jsonify({"ok": True, "message": f"工单 {wo_no} 已删除"})
    return jsonify({"error": f"未找到工单 {wo_no}"}), 404


@app.get("/api/parts")
def parts():
    inventory = json.loads((DATA_DIR / "parts_inventory.json").read_text(encoding="utf-8"))
    return jsonify(inventory["parts"])


@app.get("/api/partslog")
def partslog():
    """对话关联备件记录（自动同步，最新在前）。"""
    return jsonify(list(reversed(_read_conv_parts())))


@app.post("/api/partslog/delete")
def partslog_delete():
    """删除指定对话备件关联记录。"""
    data = request.get_json(force=True)
    pid = (data.get("id") or "").strip()
    records = [r for r in _read_conv_parts() if r["id"] != pid]
    if len(records) == len(_read_conv_parts()):
        return jsonify({"error": f"未找到记录 {pid}"}), 404
    _write_conv_parts(records)
    return jsonify({"ok": True, "message": f"记录 {pid} 已删除"})


@app.get("/api/repairs")
def repairs():
    log = json.loads((DATA_DIR / "repair_log.json").read_text(encoding="utf-8"))
    return jsonify(list(reversed(log["records"])))


@app.get("/api/predict")
def predict():
    """预测性维护点检建议（基于台账周期统计）。"""
    return jsonify({"text": predict_maintenance()})


@app.get("/api/pending")
def pending():
    """知识回流待审核队列（含已审核），前端展示闭环状态。"""
    return jsonify(list(reversed(_read_queue())))


@app.post("/api/pending/delete")
def pending_delete():
    """从知识回流队列中删除指定案例（不并入图谱）。"""
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    items = _read_queue()
    kept = [it for it in items if it.get("record_id") != rid]
    if len(kept) == len(items):
        return jsonify({"error": f"未找到记录 {rid}"}), 404
    _write_queue(kept)
    return jsonify({"ok": True, "message": f"记录 {rid} 已删除"})


@app.post("/api/review/approve")
def review_approve():
    """知识回流一键审核：案例根因并入故障树图谱。"""
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    if not rid:
        return jsonify({"error": "缺少 record_id"}), 400
    try:
        return jsonify({"message": approve(rid)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"审核并入失败：{e}"}), 500


if __name__ == "__main__":
    # threaded=False：演示模式单会话，避免多线程共享 Agent 状态
    # HF Spaces 等容器环境通过 PORT 环境变量注入端口，并需监听 0.0.0.0
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, threaded=False)
