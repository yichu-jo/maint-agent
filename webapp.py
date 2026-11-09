# -*- coding: utf-8 -*-
"""Maint-Agent Web 演示服务。

启动：python webapp.py  （浏览器打开 http://127.0.0.1:7860）
说明：单用户演示模式，会话状态保存在服务端进程内。
"""
import json
import os
import secrets
import sys
from pathlib import Path

from flask import Flask, jsonify, redirect, request, send_from_directory, session

sys.path.insert(0, str(Path(__file__).parent))

from agent import MaintAgent  # noqa: E402
from kg_review import _read_queue, approve  # noqa: E402
from tools import DATA_DIR, WORKORDER_DIR, predict_maintenance  # noqa: E402

app = Flask(__name__, static_folder="static")
STATE_DIR = Path(__file__).parent / "data"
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
    return jsonify({"reply": reply, "trace": agent.trace})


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


@app.get("/api/parts")
def parts():
    inventory = json.loads((DATA_DIR / "parts_inventory.json").read_text(encoding="utf-8"))
    return jsonify(inventory["parts"])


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
