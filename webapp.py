# -*- coding: utf-8 -*-
"""Maint-Agent Web 演示服务。

启动：python webapp.py  （浏览器打开 http://127.0.0.1:7860）
说明：按浏览器会话隔离 Agent 实例（多人同时访问互不串台），
维保数据（工单/备件/图谱）全局共享。
"""
import csv
import io
import json
import os
import re
import secrets
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, request, send_from_directory, session, stream_with_context
from flask.sessions import SecureCookieSessionInterface

sys.path.insert(0, str(Path(__file__).parent))

from agent import MaintAgent  # noqa: E402
import auth as auth_hub  # noqa: E402
from case_parse import extract_device_model  # noqa: E402
from fsm import StepFSM  # noqa: E402
import observability  # noqa: E402
import store  # noqa: E402
from kg.graph import _beta_params, next_seq_id  # noqa: E402
from kg_review import (  # noqa: E402
    _VERSIONS_LOCK,
    _is_stale,
    _read_queue,
    approve,
    delete_review,
    enqueue_review,
    ensure_draft,
    reinforce,
)
from steps import build_step  # noqa: E402
from tools import DATA_DIR, predict_maintenance  # noqa: E402
from vision import (  # noqa: E402
    MAX_IMAGE_BYTES,
    MAX_REQUEST_BYTES,
    VisionAnalyzer,
    VisionError,
    invalidate_code_table,
    prepare_image,
)

app = Flask(__name__, static_folder="static")
MAX_UPLOAD_BYTES = int(os.environ.get("MAINT_MAX_UPLOAD_MB", "16")) * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
STATE_DIR = Path(__file__).parent / "data"
_AGENTS: dict[str, MaintAgent] = {}                     # 会话ID -> Agent 实例
_SESSION_LOCKS: dict[str, threading.Lock] = {}         # 会话ID -> 独立会话锁（避免全局卡死）
_AGENTS_LOCK = threading.Lock()
_KNOWLEDGE_LOCK = threading.RLock()                     # 图谱与检索器初始化/热重载锁
_AGENTS_MAX = 30                                        # 进程内缓存上限，超出淘汰最早会话
_KG = None                                              # 全局共享：故障树知识图谱
_RETRIEVER = None                                       # 全局共享：文档检索器
vision_analyzer = VisionAnalyzer()

ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".pdf", ".txt", ".csv", ".xlsx", ".docx"}
INLINE_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CHAT_RATE_LIMIT = int(os.environ.get("MAINT_RATE_LIMIT_CHAT", "20"))
VISION_RATE_LIMIT = int(os.environ.get("MAINT_RATE_LIMIT_VISION", "10"))
DRAFT_RATE_LIMIT = int(os.environ.get("MAINT_RATE_LIMIT_DRAFT", "15"))
_RATE_BUCKETS_MAX = 512


class _RateLimiter:
    """线程安全的轻量滑动窗口限流器（按会话/端点防止 LLM 接口被刷）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, limit: int, window_sec: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            if len(self._buckets) >= _RATE_BUCKETS_MAX and key not in self._buckets:
                expired = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in expired:
                    self._buckets.pop(k, None)
                while len(self._buckets) >= _RATE_BUCKETS_MAX:
                    self._buckets.pop(next(iter(self._buckets)), None)
            q = self._buckets.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self):
        with self._lock:
            self._buckets.clear()


_RATE_LIMITER = _RateLimiter()


def _shared_knowledge():
    """知识层全局唯一：任一会话修改图谱，其他会话立即可见（双重检查锁防多线程并发重复构建）。"""
    global _KG, _RETRIEVER
    if _KG is None:
        with _KNOWLEDGE_LOCK:
            if _KG is None:
                from kg.graph import FaultTree
                from rag.retriever import HybridRetriever
                _KG = FaultTree()
                _RETRIEVER = HybridRetriever.from_env()
    return _KG, _RETRIEVER


def _reload_knowledge():
    """同时热重载图谱、RAG 检索索引与视觉码表缓存（审核并入/复现强化/回滚后调用）。"""
    with _KNOWLEDGE_LOCK:
        kg_obj, ret_obj = _shared_knowledge()
        kg_obj.reload()
        if hasattr(ret_obj, "reload"):
            ret_obj.reload()
        invalidate_code_table()

# ---------- 用户体系（企业化改造：账号登录 + 角色分级；演示口令保留） ----------
# 演示口令通过环境变量 MAINT_AGENT_PASS 修改；默认口令 maint2026
ACCESS_PASS = os.environ.get("MAINT_AGENT_PASS", "maint2026")
auth_hub.ensure_seed()                      # 首次启动播种 admin/worker 默认账号
app.secret_key = auth_hub.load_secret_key()  # 持久化 secret_key：重启不掉线
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def _is_https_request() -> bool:
    """判断是否经 HTTPS（或反向代理 HTTPS）访问，用于启用跨站 iframe Cookie 属性。"""
    if request.is_secure:
        return True
    xfp = (request.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
    if xfp == "https":
        return True
    return os.environ.get("MAINT_IFRAME_COOKIES", "").strip().lower() in ("1", "true", "yes")


class _IframeAwareSessionInterface(SecureCookieSessionInterface):
    """在 HTTPS（含魔搭反代 HTTPS）下自动下发 SameSite=None; Secure; Partitioned 会话 Cookie。"""

    def get_cookie_samesite(self, flask_app):
        return "None" if _is_https_request() else super().get_cookie_samesite(flask_app)

    def get_cookie_secure(self, flask_app):
        return True if _is_https_request() else super().get_cookie_secure(flask_app)

    def get_cookie_partitioned(self, flask_app):
        return True if _is_https_request() else super().get_cookie_partitioned(flask_app)


app.session_interface = _IframeAwareSessionInterface()


@app.before_request
def access_gate():
    """登录后放行（账号或演示口令任一）；未登录一律跳登录页（健康检查除外）。"""
    if session.get("auth"):
        return None
    if request.path in ("/login", "/logout", "/api/health", "/favicon.ico"):
        return None
    return redirect("/login")


@app.before_request
def request_context_start():
    """每请求生成 request_id + 起始时间，after_request 里记一条结构化访问日志。"""
    from flask import g
    g.rid = secrets.token_hex(6)
    g.t0 = time.time()


@app.after_request
def request_context_log(response):
    """访问日志：rid/method/path/status/ms/user/role 一行 JSON（5MB 轮转）。"""
    from flask import g
    try:
        user = (session.get("user") or {})
        observability.log_access(
            rid=getattr(g, "rid", "-"), method=request.method, path=request.path,
            status=response.status_code, ms=int((time.time() - getattr(g, "t0", time.time())) * 1000),
            user=user.get("username", ""), role=user.get("role", ""))
    except Exception:  # noqa: BLE001 - 日志失败绝不影响业务响应
        pass
    return response


@app.before_request
def vision_upload_guard():
    if request.path == "/api/vision/analyze" and (request.content_length or 0) > MAX_REQUEST_BYTES:
        return jsonify({"error": "照片请求过大，请选择 6MB 以内的图片"}), 413
    return None


@app.errorhandler(413)
def handle_request_entity_too_large(_err):
    if request.path == "/api/vision/analyze":
        return jsonify({"error": "照片请求过大，请选择 6MB 以内的图片"}), 413
    max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify({"error": f"上传文件过大，请选择 {max_mb}MB 以内的文件"}), 413


@app.get("/login")
def login():
    """登录入口：GET pw= 演示口令通道（映射为演示访客/工人角色）。"""
    pw = request.args.get("pw") or ""
    if pw and pw == ACCESS_PASS:
        session["auth"] = True
        session["user"] = {"username": "演示访客", "role": "worker", "display_name": "演示访客"}
        return redirect("/")
    return send_from_directory("static", "login.html")


@app.post("/login")
def login_submit():
    """账号密码登录：校验 users 表（PBKDF2 哈希），失败回登录页带错误标记。"""
    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""
    user = auth_hub.verify_user(username, password)
    if not user:
        return redirect("/login?err=1")   # 不回显任何输入内容，只给失败标记
    session["auth"] = True
    session["user"] = user
    return redirect("/")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.route("/logout", methods=["GET", "POST"])
def logout():
    """退出登录：清空当前会话并回登录页（JSON/POST 请求返回 ok JSON）。"""
    session.clear()
    if request.method == "POST" and (
        request.is_json or "application/json" in (request.headers.get("Accept") or "")
    ):
        return jsonify({"ok": True})
    return redirect("/login")


@app.get("/api/me")
def api_me():
    """返回当前登录账号与角色，供顶部身份徽标展示。"""
    user = session.get("user") or {}
    role = user.get("role", "worker")
    return jsonify({
        "username": user.get("username", ""),
        "display_name": user.get("display_name") or user.get("username", ""),
        "role": role,
        "role_label": "管理员" if role == "admin" else "工人",
    })


def current_role() -> str:
    """当前登录角色（未登录视为 worker 下限）。"""
    return (session.get("user") or {}).get("role", "worker")


def _admin_denied():
    """统一的管理员权限拒绝响应。"""
    return jsonify({"error": "需要管理员账号（admin）执行该操作"}), 403


def require_admin(fn):
    """RBAC 统一装饰器：管理员或高危变更接口必须具备 admin 角色。"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if current_role() != "admin":
            return _admin_denied()
        return fn(*args, **kwargs)
    return wrapper


@app.get("/api/health")
def health():
    """存活/就绪探针（免登录门）：服务、数据库、传感线程、LLM 计量。

    企业化用途：负载均衡/容器健康检查、监控抓取。不暴露任何敏感信息。
    """
    checks = {}
    ok = True
    try:   # SQLite 就绪
        with store._lock:
            store._connect().execute("SELECT 1").fetchone()
        checks["db"] = "ok"
    except Exception:  # noqa: BLE001
        checks["db"] = "fail"
        ok = False
    checks["sensor_thread"] = "alive" if sensor_hub._started else "stopped"  # noqa: SLF001
    u = observability.usage_snapshot()
    try:
        persisted_sessions = store.count_sessions()
    except Exception:  # noqa: BLE001
        persisted_sessions = None
    return jsonify({
        "status": "ok" if ok else "degraded",
        "uptime_s": u["uptime_s"],
        "kg_version": (_shared_knowledge()[0].data["meta"]["version"] if _KG else None),
        "rag": (_RETRIEVER.status() if _RETRIEVER and hasattr(_RETRIEVER, "status") else None),
        "sessions": len(_AGENTS),
        "sessions_persisted": persisted_sessions,
        "llm": {"calls": u["calls"], "prompt_tokens": u["prompt_tokens"],
                "completion_tokens": u["completion_tokens"], "failures": u["failures"]},
        "checks": checks,
    }), (200 if ok else 503)


@app.post("/api/rag/search")
def rag_search():
    """检索调试与双路召回对比入口（BM25 / 向量 / RRF 融合结果）。"""
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "缺少检索关键词 query"}), 400
    try:
        top_k = min(max(int(data.get("top_k") or 3), 1), 10)
    except (TypeError, ValueError):
        top_k = 3
    _, retriever = _shared_knowledge()
    if hasattr(retriever, "search_with_debug"):
        return jsonify(retriever.search_with_debug(query, top_k=top_k))
    hits = retriever.search(query, top_k=top_k)
    return jsonify({"mode": "bm25-only", "embedder": "none", "hits": hits,
                    "bm25_hits": hits, "vector_hits": []})


def _session_id() -> str:
    """登录后为每个浏览器签发稳定会话 ID（隔离对话历史用）。"""
    sid = session.get("sid")
    if not sid:
        sid = secrets.token_hex(8)
        session["sid"] = sid
    return sid


def _get_session_lock(sid: str) -> threading.Lock:
    with _AGENTS_LOCK:
        lock = _SESSION_LOCKS.get(sid)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[sid] = lock
        return lock


def _peek_agent() -> MaintAgent | None:
    """只读取当前会话已有的内存 Agent，不触发初始化（避免非对话页面依赖 LLM Key 或占用会话池）。"""
    sid = session.get("sid")
    if not sid:
        return None
    with _AGENTS_LOCK:
        return _AGENTS.get(sid)


def _peek_session_state() -> dict | None:
    """读取当前会话状态（内存优先，未命中则读 SQLite 持久化记录），无需初始化 MaintAgent。"""
    sid = session.get("sid")
    if not sid:
        return None
    agent = _peek_agent()
    if agent is not None:
        if hasattr(agent, "export_state"):
            return agent.export_state()
        fsm_obj = getattr(agent, "fsm", None)
        return {
            "messages": list(getattr(agent, "messages", [])),
            "fsm": fsm_obj.to_dict() if hasattr(fsm_obj, "to_dict") else (fsm_obj.snapshot() if fsm_obj else None),
            "fsm_snapshot": getattr(agent, "fsm_snapshot", None),
        }
    return store.load_session_state(sid)


def _persist_agent_state(sid: str, agent, username: str = "") -> None:
    """每轮交互后将对话历史与 StepFSM 快照落盘至 SQLite，支持断点续查。"""
    if hasattr(agent, "export_state"):
        store.save_session_state(sid, agent.export_state(), username=username)


def get_agent() -> MaintAgent:
    """按浏览器会话取 Agent 实例；内存未命中时自动从 SQLite 恢复会话历史与 StepFSM 状态。"""
    sid = _session_id()
    with _AGENTS_LOCK:
        agent = _AGENTS.get(sid)
        if agent is None:
            kg, retriever = _shared_knowledge()
            agent = MaintAgent(kg=kg, retriever=retriever)
            saved = store.load_session_state(sid)
            if saved:
                agent.import_state(saved)
            _AGENTS[sid] = agent
            _SESSION_LOCKS.setdefault(sid, threading.Lock())
            while len(_AGENTS) > _AGENTS_MAX:   # 淘汰最早创建的会话（状态已落盘 SQLite，随时无感恢复）
                evicted = next(iter(_AGENTS))
                _AGENTS.pop(evicted, None)
                _SESSION_LOCKS.pop(evicted, None)
        return agent


# ---------- 页面 ----------

@app.get("/")
def index():
    sensor_hub.ensure_started()
    return send_from_directory("static", "index.html")


@app.get("/dashboard")
def page_dashboard():
    """数据仪表盘独立页面。"""
    return send_from_directory("static", "dashboard.html")


@app.get("/maint")
def page_maint():
    """预防性保养 & 点检独立页面。"""
    return send_from_directory("static", "maint.html")


@app.get("/kgadmin")
def page_kgadmin():
    """知识图谱后台管理独立页面。"""
    return send_from_directory("static", "kgadmin.html")


# ---------- 对话 ----------

def _extract_device(text: str) -> str:
    known = (_shared_knowledge()[0].data.get("meta") or {}).get("devices")
    model, _, _ = extract_device_model(text, known)
    return model or "未指定设备"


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
    """对话自动同步生成工单（与工具版同格式，额外带来源标记），写入 SQLite。"""
    today = datetime.now().strftime("%Y%m%d")
    wo_no = next_seq_id(f"WO-{today}-", (o.get("工单号", "") for o in store.list_workorders()))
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
    store.add_workorder(order)
    return wo_no


def _read_conv_parts() -> list[dict]:
    return store.list_conv_parts()


def _add_conv_part(record: dict):
    store.add_conv_part(record)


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
        _add_conv_part({
            "id": cp_id,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": device,
            "fault": message[:40],
            "wo_no": wo_no or "",
            "parts": parts,
        })

        # 3) 知识回流待审核队列（若本轮已调 log_repair 则不再重复入队；统一写入 SQLite 消除竞态）
        kg_id = None
        if not any(t.startswith("log_repair") for t in agent.trace):
            kg_id = f"K-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            enqueue_review({
                "record_id": kg_id, "device": device, "fault": message[:60],
                "root_cause": suspect, "action": reply[:200],
                "status": "待人工审核后并入故障树图谱", "source": "对话自动同步",
            })

        return {"wo_no": wo_no, "parts_log_id": cp_id, "kg_id": kg_id,
                "fault": fault["name"], "parts": parts}
    except Exception as e:  # noqa: BLE001 - 同步失败不影响对话
        return {"error": str(e)}


_REPAIR_ID_RE = re.compile(r"维修记录已入库：(R-\d{8}-\d{3,})")


def _extract_turn_repair_ids(agent) -> list[str]:
    """提取当前轮次中经 log_repair 入库的记录编号，确保已验证修复案例自动触发后台 AI 草案抽取。"""
    trace = getattr(agent, "trace", None) or []
    if not any(str(t).startswith("log_repair") for t in trace):
        return []
    msgs = getattr(agent, "messages", None) or []
    found: list[str] = []
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user":
            break
        if m.get("role") == "tool":
            for rid in _REPAIR_ID_RE.findall(str(m.get("content") or "")):
                if rid not in found:
                    found.append(rid)
    return found


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True)
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "空消息"}), 400
    sid = _session_id()
    if not _RATE_LIMITER.allow(f"chat:{sid}", CHAT_RATE_LIMIT):
        return jsonify({"error": "请求过于频繁，请稍后再试"}), 429
    try:
        agent = get_agent()
    except Exception as e:  # noqa: BLE001 - 未配置 Key 等初始化异常返回 JSON 错误，不爆 HTML 500
        return jsonify({"error": f"服务未就绪：{e}"}), 500
    username = (session.get("user") or {}).get("username", "")
    lock = _get_session_lock(sid)
    with lock:
        agent.trace.clear()
        try:
            reply = agent.chat(message)
        except Exception as e:  # noqa: BLE001 - 将异常转为可读错误响应
            return jsonify({"error": f"调用失败：{e}"}), 500
        _persist_agent_state(sid, agent, username=username)
        repair_ids = _extract_turn_repair_ids(agent)
    sync = _sync_conversation(message, reply, agent)
    kg_id = sync.get("kg_id")
    for draft_id in ([kg_id] if kg_id else []) + repair_ids:
        _spawn_draft_worker(_draft_worker, draft_id)
    step = build_step(reply, getattr(agent, "step", None))
    return jsonify({
        "reply": reply, "trace": agent.trace, "sync": sync,
        "step": step, "citations": agent.citations,
        "fsm": getattr(agent, "fsm_snapshot", None),
        "fsm_alert": getattr(agent, "fsm_alert", None),
    })


@app.post("/api/chat/stream")
def chat_stream():
    """SSE 全链路流式接口：实时推送 tool_start/tool_end/fsm_alert/token/final 事件。"""
    data = request.get_json(force=True)
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "空消息"}), 400
    sid = _session_id()
    if not _RATE_LIMITER.allow(f"chat:{sid}", CHAT_RATE_LIMIT):
        return jsonify({"error": "请求过于频繁，请稍后再试"}), 429
    try:
        agent = get_agent()
    except Exception as e:  # noqa: BLE001 - 未配置 Key 等初始化异常转为可读 JSON，避免前端解析 500 HTML 崩溃
        return jsonify({"error": f"服务未就绪：{e}"}), 500
    username = (session.get("user") or {}).get("username", "")
    lock = _get_session_lock(sid)

    def generate():
        reply = ""
        ttft_ms = 0
        try:
            with lock:
                agent.trace.clear()
                if hasattr(agent, "chat_stream"):
                    for ev in agent.chat_stream(message):
                        kind = ev.get("type")
                        if kind == "done":
                            reply = ev.get("reply", "")
                            ttft_ms = ev.get("ttft_ms", 0)
                        elif kind in ("tool_start", "tool_end", "fsm_alert", "token"):
                            yield _sse_event(kind, ev)
                else:
                    reply = agent.chat(message)
                    if reply:
                        yield _sse_event("token", {"type": "token", "text": reply})
                _persist_agent_state(sid, agent, username=username)
                repair_ids = _extract_turn_repair_ids(agent)
            sync = _sync_conversation(message, reply, agent)
            kg_id = sync.get("kg_id")
            for draft_id in ([kg_id] if kg_id else []) + repair_ids:
                _spawn_draft_worker(_draft_worker, draft_id)
            step = build_step(reply, getattr(agent, "step", None))
            yield _sse_event("final", {
                "reply": reply,
                "trace": agent.trace,
                "sync": sync,
                "step": step,
                "citations": agent.citations,
                "fsm": getattr(agent, "fsm_snapshot", None),
                "fsm_alert": getattr(agent, "fsm_alert", None),
                "ttft_ms": ttft_ms,
            })
        except Exception as e:  # noqa: BLE001 - 流式异常转可读错误事件
            yield _sse_event("error", {"error": f"调用失败：{e}"})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/fsm")
def fsm_state():
    """当前会话的检修步骤状态机快照（支持进程重启/容器重部署后恢复进度卡）。"""
    state = _peek_session_state()
    if not state:
        return jsonify({"fsm": None})
    fsm_data = state.get("fsm")
    if isinstance(fsm_data, dict):
        return jsonify({"fsm": StepFSM.from_dict(fsm_data).snapshot()})
    return jsonify({"fsm": state.get("fsm_snapshot")})


_DRAFT_THREADS_LOCK = threading.Lock()
_DRAFT_THREADS: list[threading.Thread] = []


def _spawn_draft_worker(fn, arg: str) -> None:
    t = threading.Thread(target=fn, args=(arg,), daemon=True)
    with _DRAFT_THREADS_LOCK:
        _DRAFT_THREADS[:] = [th for th in _DRAFT_THREADS if th.is_alive()]
        _DRAFT_THREADS.append(t)
    t.start()


def wait_draft_workers(timeout: float = 5.0) -> None:
    """等待后台草案线程结束（供测试清理时调用，防止跨越测试用例生命周期）。"""
    with _DRAFT_THREADS_LOCK:
        threads = list(_DRAFT_THREADS)
    for t in threads:
        t.join(timeout=timeout)


def _draft_worker(record_id: str):
    """后台草案线程：失败只标记队列状态，绝不影响对话主流程。"""
    try:
        ensure_draft(record_id)
        _reload_knowledge()   # 高置信自动入库时同步刷新共享图谱与 RAG 索引
    except Exception:  # noqa: BLE001
        pass


@app.post("/api/reset")
def reset():
    """清空当前浏览器会话的对话历史与持久化状态，恢复初始会话。"""
    sid = _session_id()
    with _AGENTS_LOCK:
        _AGENTS.pop(sid, None)
        _SESSION_LOCKS.pop(sid, None)
    store.delete_session_state(sid)
    return jsonify({"ok": True})


@app.get("/api/vision/status")
def vision_status():
    return jsonify(vision_analyzer.status())


@app.post("/api/vision/analyze")
def vision_analyze():
    """提取照片中的报警码与可见异常；此接口不进入对话、不写任何维保数据。"""
    sid = _session_id()
    if not _RATE_LIMITER.allow(f"vision:{sid}", VISION_RATE_LIMIT):
        return jsonify({"error": "识别请求过于频繁，请稍后再试"}), 429
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "未收到照片"}), 400
    try:
        data = upload.read(MAX_IMAGE_BYTES + 1)
        result = vision_analyzer.analyze(prepare_image(data))
    except VisionError as e:
        return jsonify({"error": str(e)}), e.status_code
    return jsonify(result)


# ---------- 传感器仿真（PLC 数据对接演示通道） ----------

import sensors as sensor_hub  # noqa: E402
import plc_link as plc_hub  # noqa: E402


@app.get("/api/sensors")
def api_sensors():
    """实时读数 + 最近告警事件 + 协议层状态（仪表盘传感器面板）。"""
    sensor_hub.ensure_started()
    return jsonify({"readings": sensor_hub.readings(), "events": sensor_hub.events(12),
                    "plc": plc_hub.status()})


@app.post("/api/sensors/inject")
def api_sensors_inject():
    """演示注入：确定性触发一次异常工况。"""
    sensor_hub.ensure_started()
    data = request.get_json(silent=True) or {}
    return jsonify(sensor_hub.inject(data.get("device") or "VMC850", data.get("metric")))


@app.get("/api/sensors/proactive")
def api_sensors_proactive():
    """Agent 主动告警投递：按浏览器会话去重，每个事件只推一次；新会话不收历史告警。"""
    sensor_hub.ensure_started()
    return jsonify({"alerts": sensor_hub.undelivered_for(_session_id())})


@app.get("/api/history")
def api_history():
    """恢复对话记录（支持内存缓存与 SQLite 持久化双路径）；新会话返回空列表。"""
    state = _peek_session_state()
    msgs = []
    for m in (state or {}).get("messages", []):
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "text": str(content)})
    return jsonify({"messages": msgs})


# ---------- 数据面板 ----------

@app.get("/api/kg")
def kg():
    """故障树全量数据（补充后验概率等学习派生字段），前端渲染图谱面板。"""
    data = _shared_knowledge()[0].data
    causes = {}
    for cid, c in data["causes"].items():
        alpha, beta = _beta_params(c)
        item = dict(c)
        item["posterior"] = round(alpha / (alpha + beta), 3)
        item["learned"] = float((c.get("stats") or {}).get("hits", 0)) > 0
        causes[cid] = item
    out = dict(data)
    out["causes"] = causes
    return jsonify(out)


@app.get("/api/kg/learning/<fault_id>")
def api_kg_learning(fault_id):
    """贝叶斯排查策略学习视图：当前后验排序 + 与纯先验排序的名次对比。"""
    ft = _shared_knowledge()[0]
    return jsonify({
        "fault_id": fault_id,
        "causes": ft.ranked_causes(fault_id),
        "delta": ft.ranking_delta(fault_id),
    })


@app.post("/api/kg/learning/reset")
@require_admin
def api_kg_learning_reset():
    """清空图谱学习统计（需管理员）。"""
    data = request.get_json(silent=True) or {}
    ft = _shared_knowledge()[0]
    cleared = ft.reset_stats(data.get("fault_id"))
    if cleared:
        _kg_log(f"清空排查策略学习统计（{cleared} 个诱因）")
    return jsonify({"ok": True, "cleared": cleared, "version": ft.data["meta"]["version"]})


@app.get("/api/workorders")
def workorders():
    return jsonify(store.list_workorders())


@app.post("/api/workorders/delete")
@require_admin
def workorder_delete():
    """删除指定工单（需管理员）。"""
    data = request.get_json(force=True)
    wo_no = (data.get("wo_no") or "").strip()
    if not re.fullmatch(r"WO-\d{8}-\d{3}", wo_no):
        return jsonify({"error": "工单号格式不正确"}), 400
    if store.delete_workorder(wo_no):
        return jsonify({"ok": True, "message": f"工单 {wo_no} 已删除"})
    return jsonify({"error": f"未找到工单 {wo_no}"}), 404


@app.get("/api/parts")
def parts():
    return jsonify(store.list_parts())


@app.get("/api/partslog")
def partslog():
    """对话关联备件记录（自动同步，最新在前）。"""
    return jsonify(list(reversed(_read_conv_parts())))


@app.post("/api/partslog/delete")
@require_admin
def partslog_delete():
    """删除指定对话备件关联记录（需管理员）。"""
    data = request.get_json(force=True)
    pid = (data.get("id") or "").strip()
    if not store.delete_conv_part(pid):
        return jsonify({"error": f"未找到记录 {pid}"}), 404
    return jsonify({"ok": True, "message": f"记录 {pid} 已删除"})


@app.get("/api/repairs")
def repairs():
    return jsonify(list(reversed(store.list_repairs())))


@app.get("/api/predict")
def predict():
    """预测性维护点检建议（基于台账周期统计）。"""
    return jsonify({"text": predict_maintenance()})


@app.get("/api/pending")
def pending():
    """知识回流待审核队列（含已审核），前端展示闭环状态。"""
    items = list(reversed(_read_queue()))
    # 自愈：容器休眠/重启导致草案线程死亡、状态卡在"正在抽取"的记录，后台重建
    for it in items:
        if _is_stale(it) and it["record_id"] not in _DRAFT_RETRYING:
            _DRAFT_RETRYING.add(it["record_id"])
            _spawn_draft_worker(_draft_retry, it["record_id"])
    return jsonify(items)


_DRAFT_RETRYING = set()   # 正在重建草案的记录 ID，防止每次刷新重复起线程


def _draft_retry(record_id: str):
    try:
        ensure_draft(record_id)
        _reload_knowledge()   # 自愈重建可能触发自动入库，同步刷新共享图谱与 RAG
    except Exception:  # noqa: BLE001
        pass
    finally:
        _DRAFT_RETRYING.discard(record_id)


@app.post("/api/pending/draft")
@require_admin
def pending_draft():
    """AI 预审核：为回流案例生成/重新生成结构化图谱草案（需管理员 + 滑动窗口限流）。"""
    sid = _session_id()
    if not _RATE_LIMITER.allow(f"draft:{sid}", DRAFT_RATE_LIMIT):
        return jsonify({"error": "草案生成请求过于频繁，请稍后再试"}), 429
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    force = bool(data.get("force"))
    if not rid:
        return jsonify({"error": "缺少 record_id"}), 400
    rec = ensure_draft(rid, force=force)
    if rec is None:
        return jsonify({"error": f"未找到记录 {rid}"}), 404
    _reload_knowledge()   # 自动入库/草案更新后刷新共享图谱与 RAG，保证各会话立即可见
    return jsonify(rec)


@app.post("/api/pending/delete")
@require_admin
def pending_delete():
    """从知识回流队列中删除指定案例（不并入图谱，需管理员）。"""
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    if not delete_review(rid):
        return jsonify({"error": f"未找到记录 {rid}"}), 404
    return jsonify({"ok": True, "message": f"记录 {rid} 已删除"})


@app.post("/api/review/approve")
@require_admin
def review_approve():
    """知识回流一键审核：案例根因并入故障树图谱（需管理员）。"""
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    if not rid:
        return jsonify({"error": "缺少 record_id"}), 400
    try:
        msg = approve(rid)
        _reload_knowledge()   # 审核写入走独立实例，原地刷新共享图谱与 RAG 索引
        return jsonify({"message": msg})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"审核并入失败：{e}"}), 500


@app.post("/api/review/reinforce")
@require_admin
def review_reinforce():
    """复现强化已有诱因：不新建重复节点，直接更新贝叶斯后验并同步 RAG（需管理员）。"""
    data = request.get_json(force=True)
    rid = (data.get("record_id") or "").strip()
    if not rid:
        return jsonify({"error": "缺少 record_id"}), 400
    try:
        msg = reinforce(rid, data.get("fault_id"), data.get("cause_id"))
        _reload_knowledge()
        return jsonify({"message": msg})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"复现强化失败：{e}"}), 500


# ============================================================
# 数据仪表盘
# ============================================================

UPLOAD_DIR = STATE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 点检清单模板（线上点检，支持勾选与现场照片上传）
CHECKLIST_ITEMS = [
    {"id": "CK1", "device": "VMC850", "item": "导轨润滑油位在标线以上", "tip": "油位低于标线需补注 46 号导轨油"},
    {"id": "CK2", "device": "VMC850", "item": "气源压力 0.5~0.6MPa", "tip": "低于 0.45MPa 先查漏再排查气阀"},
    {"id": "CK3", "device": "VMC850", "item": "主轴运转无异响、外壳无异常发热", "tip": "烫手立即降速停机检查"},
    {"id": "CK4", "device": "VMC850", "item": "电柜风扇运转正常、滤网无堵塞", "tip": "滤网发黑按需更换滤芯"},
    {"id": "CK5", "device": "VMC650", "item": "切削液浓度 5%~8%", "tip": "用浓度计测量，不足时补加原液"},
    {"id": "CK6", "device": "VMC650", "item": "排屑器运行顺畅、无卡滞", "tip": "卡滞时先停机断电再清理"},
    {"id": "CK7", "device": "CK6140", "item": "液压卡盘夹紧压力与电动刀架锁紧正常", "tip": "卡盘压力不稳或刀架未锁紧严禁启动主轴"},
]


_JSON_STATE_LOCK = _VERSIONS_LOCK   # 与 kg_review 版本日志共用可重入锁，保证多线程读写互斥


def _read_json(path: Path, default):
    with _JSON_STATE_LOCK:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 数据文件损坏按空处理，不阻塞页面
            return default


def _write_json(path: Path, obj):
    payload = json.dumps(obj, ensure_ascii=False, indent=2)
    with _JSON_STATE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)


def _maint_due(task: dict) -> str:
    last = task.get("last_done") or task.get("created", "2026-01-01")
    d = datetime.strptime(last, "%Y-%m-%d") + timedelta(days=task.get("cycle_days", 30))
    return d.strftime("%Y-%m-%d")


@app.get("/api/dashboard")
def dashboard():
    """总览首页一次性数据：设备状态、指标、故障TOP、紧急告警、待办保养。"""
    kg = _shared_knowledge()[0]
    devices = _read_json(STATE_DIR / "devices.json", {"devices": []})["devices"]
    repairs = store.list_repairs()
    orders = store.list_workorders()
    tasks = _read_json(STATE_DIR / "maint_tasks.json", {"tasks": []})["tasks"]

    today = datetime.now().strftime("%Y-%m-%d")
    month = today[:7]
    status_count = {"在线": 0, "离线": 0, "预警": 0, "故障": 0}
    for d in devices:
        status_count[d.get("status", "在线")] = status_count.get(d.get("status", "在线"), 0) + 1

    today_faults = [r for r in repairs if r.get("date") == today]
    wo_today = [o for o in orders if (o.get("创建时间") or "")[:10] == today]
    month_downtime = sum(r.get("downtime_minutes", 0) for r in repairs if r.get("date", "").startswith(month))

    cutoff = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    recent = [r for r in repairs if r.get("date", "") >= cutoff]
    mttr = round(sum(r.get("downtime_minutes", 0) for r in recent) / len(recent)) if recent else 0
    # MTBF 仿真口径：每台设备按 16h/天运转，近 30 天总运转时长 / 故障次数
    faults_30d = len(recent) or 1
    mtbf = round(16 * max(len(devices), 1) * 30 / faults_30d)

    # 故障 TOP 排行：按图谱故障名归并统计（近 90 天）
    cutoff90 = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
    top: dict[str, int] = {}
    for r in repairs:
        if r.get("date", "") < cutoff90:
            continue
        f = kg.match_fault(r.get("fault", ""))
        key = f["name"] if f else (r.get("fault", "") or "其他")[:12]
        top[key] = top.get(key, 0) + 1
    top_list = [{"name": k, "count": v} for k, v in sorted(top.items(), key=lambda x: -x[1])[:5]]

    urgent_orders = [o for o in orders if o.get("优先级") == "高" and o.get("状态") == "待处理"]
    urgent_faults = [{"id": fid, **f} for fid, f in kg.faults.items() if f.get("severity") == "高"]

    # 待办维保：7 天内到期或已逾期
    pending_maint = []
    for t in tasks:
        due = _maint_due(t)
        if due <= (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d"):
            pending_maint.append({**t, "next_due": due,
                                  "overdue": due < today})

    return jsonify({
        "devices": {"total": len(devices), "status": status_count, "list": devices},
        "metrics": {
            "today_faults": len(today_faults) + len(wo_today),
            "month_downtime_h": round(month_downtime / 60, 1),
            "mttr_min": mttr,
            "mtbf_h": mtbf,
        },
        "fault_top": top_list,
        "urgent_orders": urgent_orders,
        "urgent_faults": urgent_faults,
        "pending_maint": pending_maint,
    })


# ============================================================
# 预防性保养 & 点检
# ============================================================

@app.get("/api/maint/tasks")
def maint_tasks():
    tasks = _read_json(STATE_DIR / "maint_tasks.json", {"tasks": []})["tasks"]
    today = datetime.now().strftime("%Y-%m-%d")
    out = [{**t, "next_due": _maint_due(t), "overdue": _maint_due(t) < today} for t in tasks]
    return jsonify(out)


@app.post("/api/maint/tasks")
def maint_task_add():
    data = request.get_json(force=True)
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "请填写保养项目名称"}), 400
    tasks = _read_json(STATE_DIR / "maint_tasks.json", {"tasks": []})["tasks"]
    tid = next_seq_id("MT-", (t.get("id", "") for t in tasks))
    raw_cycle = data.get("cycle_days")
    try:
        cycle_days = max(1, int(30 if raw_cycle in (None, "") else raw_cycle))
    except (TypeError, ValueError):
        cycle_days = 30
    last_done = (data.get("last_done") or "").strip() or datetime.now().strftime("%Y-%m-%d")
    try:
        datetime.strptime(last_done, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "上次执行日格式需为 YYYY-MM-DD"}), 400
    task = {
        "id": tid, "device": (data.get("device") or "VMC850").strip(),
        "name": name, "cycle_days": cycle_days,
        "last_done": last_done,
        "owner": (data.get("owner") or "未指定").strip(),
        "note": (data.get("note") or "").strip(),
    }
    tasks.append(task)
    _write_json(STATE_DIR / "maint_tasks.json", {"tasks": tasks})
    return jsonify({"ok": True, "task": {**task, "next_due": _maint_due(task)}})


@app.post("/api/maint/tasks/done")
def maint_task_done():
    """完成一次保养：写入历史记录并按周期顺推下次到期日。"""
    data = request.get_json(force=True)
    tid = (data.get("task_id") or "").strip()
    tasks = _read_json(STATE_DIR / "maint_tasks.json", {"tasks": []})["tasks"]
    task = next((t for t in tasks if t["id"] == tid), None)
    if not task:
        return jsonify({"error": f"未找到保养任务 {tid}"}), 404
    today = datetime.now().strftime("%Y-%m-%d")
    task["last_done"] = today
    _write_json(STATE_DIR / "maint_tasks.json", {"tasks": tasks})

    history = _read_json(STATE_DIR / "maint_history.json", {"records": []})["records"]
    hid = f"MH-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    history.insert(0, {
        "id": hid, "date": today, "task": tid, "device": task["device"],
        "name": task["name"], "executor": task.get("owner", ""),
        "result": (data.get("note") or "按周期完成保养").strip(), "photos": [],
    })
    _write_json(STATE_DIR / "maint_history.json", {"records": history})
    return jsonify({"ok": True, "next_due": _maint_due(task)})


@app.post("/api/maint/tasks/delete")
@require_admin
def maint_task_delete():
    data = request.get_json(force=True)
    tid = (data.get("task_id") or "").strip()
    tasks = _read_json(STATE_DIR / "maint_tasks.json", {"tasks": []})["tasks"]
    kept = [t for t in tasks if t["id"] != tid]
    if len(kept) == len(tasks):
        return jsonify({"error": f"未找到任务 {tid}"}), 404
    _write_json(STATE_DIR / "maint_tasks.json", {"tasks": kept})
    return jsonify({"ok": True})


@app.get("/api/maint/history")
def maint_history():
    return jsonify(_read_json(STATE_DIR / "maint_history.json", {"records": []})["records"])


@app.post("/api/maint/history/delete")
@require_admin
def maint_history_delete():
    data = request.get_json(force=True)
    hid = (data.get("id") or "").strip()
    records = _read_json(STATE_DIR / "maint_history.json", {"records": []})["records"]
    kept = [r for r in records if r["id"] != hid]
    if len(kept) == len(records):
        return jsonify({"error": f"未找到记录 {hid}"}), 404
    _write_json(STATE_DIR / "maint_history.json", {"records": kept})
    return jsonify({"ok": True})


@app.get("/api/maint/checklist")
def maint_checklist():
    """今日点检清单：模板 + 当日勾选状态（含照片）。"""
    day = datetime.now().strftime("%Y-%m-%d")
    recs = _read_json(STATE_DIR / "checklist_records.json", {})
    today_state = recs.get(day, {})
    out = [{**it, **today_state.get(it["id"], {})} for it in CHECKLIST_ITEMS]
    return jsonify({"date": day, "items": out})


@app.post("/api/maint/checklist/toggle")
def maint_checklist_toggle():
    data = request.get_json(force=True)
    item_id = (data.get("item_id") or "").strip()
    if item_id not in {it["id"] for it in CHECKLIST_ITEMS}:
        return jsonify({"error": f"未知点检项 {item_id}"}), 400
    day = datetime.now().strftime("%Y-%m-%d")
    recs = _read_json(STATE_DIR / "checklist_records.json", {})
    state = recs.setdefault(day, {})
    prev = state.get(item_id) or {}
    if "photo" in data:
        raw_photo = (data.get("photo") or "").strip()
        if raw_photo:
            clean_name = Path(raw_photo).name
            if (
                clean_name != raw_photo
                or "/" in raw_photo
                or "\\" in raw_photo
                or Path(clean_name).suffix.lower() not in INLINE_IMAGE_EXTS
            ):
                return jsonify({"error": "非法照片文件名"}), 400
            safe_photo = clean_name
        else:
            safe_photo = ""
    else:
        safe_photo = prev.get("photo", "")
    note_val = (data.get("note") or "").strip() if "note" in data else prev.get("note", "")
    state[item_id] = {
        "checked": bool(data.get("checked")),
        "photo": safe_photo,
        "note": note_val,
        "time": datetime.now().strftime("%H:%M"),
    }
    _write_json(STATE_DIR / "checklist_records.json", recs)
    return jsonify({"ok": True})


@app.post("/api/upload")
def upload():
    """通用文件上传（现场照片 / 图纸文档），存 data/uploads（限制扩展名白名单）。"""
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "未收到文件"}), 400
    ext = Path(f.filename).suffix.lower()[:8]
    if ext not in ALLOWED_UPLOAD_EXTS:
        return jsonify({"error": f"不支持的文件类型：{ext or '无扩展名'}"}), 400
    name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(3)}{ext}"
    f.save(UPLOAD_DIR / name)
    return jsonify({"ok": True, "file": name, "url": f"/uploads/{name}"})


@app.get("/uploads/<path:name>")
def uploaded_file(name):
    ext = Path(name).suffix.lower()
    resp = send_from_directory(UPLOAD_DIR, name, as_attachment=(ext not in INLINE_IMAGE_EXTS))
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


# ============================================================
# 知识图谱后台管理（增删改 / 文档 / Excel 导入 / 版本）
# ============================================================

def _kg_log(action: str) -> str:
    """写回图谱（版本号自动 +0.1 + 留存快照）并记录版本日志。"""
    kg = _shared_knowledge()[0]
    try:
        kg.save(action=action)
    except TypeError:
        kg.save()
    invalidate_code_table()
    ver = kg.data["meta"]["version"]
    log = _read_json(STATE_DIR / "kg_versions.json", [])
    log.insert(0, {"version": ver, "time": datetime.now().strftime("%Y-%m-%d %H:%M"), "action": action})
    _write_json(STATE_DIR / "kg_versions.json", log[:50])
    return ver


@app.get("/api/kg/snapshots")
def kg_snapshots():
    """列出可回滚的图谱版本快照。"""
    return jsonify(store.list_kg_snapshots())


@app.post("/api/kg/rollback")
@require_admin
def kg_rollback():
    """将故障树回滚到指定快照版本（需管理员）。"""
    data = request.get_json(force=True)
    version = str(data.get("version") or "").strip()
    if not version:
        return jsonify({"error": "缺少目标版本号 version"}), 400
    kg = _shared_knowledge()[0]
    try:
        new_ver = kg.rollback(version)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    log = _read_json(STATE_DIR / "kg_versions.json", [])
    log.insert(0, {"version": new_ver, "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "action": f"回滚至快照 v{version}"})
    _write_json(STATE_DIR / "kg_versions.json", log[:50])
    _reload_knowledge()
    return jsonify({"ok": True, "version": new_ver, "rolled_back_to": version})


def _split_codes(text) -> list[str]:
    if isinstance(text, (list, tuple)):
        text = " ".join(str(x) for x in text)
    return [w.strip() for w in re.split(r"[,，、/;；\s]+", str(text or "")) if w.strip()]


def _ensure_meta_device(kg, device: str) -> None:
    """将有效的新设备型号自动纳入 meta.devices，保证图谱视图与下拉列表同步显示。"""
    dev = (device or "").strip()
    if not dev or dev == "未指定设备":
        return
    meta = kg.data.setdefault("meta", {})
    devs = meta.setdefault("devices", [])
    if dev not in devs:
        devs.append(dev)


@app.post("/api/kg/fault/save")
@require_admin
def kg_fault_save():
    data = request.get_json(force=True)
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "故障名称不能为空"}), 400
    kg = _shared_knowledge()[0]
    default_dev = ((kg.data.get("meta") or {}).get("devices") or ["VMC850"])[0]
    fid = (data.get("id") or "").strip()
    fields = {
        "name": name,
        "device": (data.get("device") or default_dev).strip() or default_dev,
        "alarm_codes": _split_codes(data.get("alarm_codes") or ""),
        "phenomenon": (data.get("phenomenon") or "").strip(),
        "severity": (data.get("severity") or "中").strip(),
        "risk_note": (data.get("risk_note") or "").strip(),
    }
    tags = _split_codes(data.get("tags") or "")
    if tags:
        fields["tags"] = tags
    _ensure_meta_device(kg, fields["device"])
    if fid and fid in kg.faults:
        kg.faults[fid].update(fields)
        if not tags and "tags" in data:
            kg.faults[fid].pop("tags", None)
        action = f"更新故障节点 {name}"
    else:
        fid = next_seq_id("F_CUSTOM_", kg.faults.keys())
        fields["causes"] = []
        kg.faults[fid] = fields
        action = f"新增故障节点 {name}"
    ver = _kg_log(action)
    return jsonify({"ok": True, "id": fid, "version": ver})


@app.post("/api/kg/fault/delete")
@require_admin
def kg_fault_delete():
    data = request.get_json(force=True)
    fid = (data.get("id") or "").strip()
    kg = _shared_knowledge()[0]
    if fid not in kg.faults:
        return jsonify({"error": f"未找到故障 {fid}"}), 404
    name = kg.faults[fid]["name"]
    del kg.faults[fid]
    # 清理不再被任何故障引用的诱因，避免孤儿节点
    used = {cid for f in kg.faults.values() for cid in f["causes"]}
    for cid in [c for c in kg.causes if c not in used]:
        del kg.causes[cid]
    ver = _kg_log(f"删除故障节点 {name}")
    return jsonify({"ok": True, "version": ver})


@app.post("/api/kg/cause/save")
@require_admin
def kg_cause_save():
    data = request.get_json(force=True)
    fault_id = (data.get("fault_id") or "").strip()
    name = (data.get("name") or "").strip()
    kg = _shared_knowledge()[0]
    if fault_id not in kg.faults:
        return jsonify({"error": f"未找到故障 {fault_id}"}), 404
    if not name:
        return jsonify({"error": "诱因名称不能为空"}), 400
    raw_steps = data.get("check_steps") or ""
    if isinstance(raw_steps, (list, tuple)):
        steps = [str(ln).strip() for ln in raw_steps if str(ln).strip()]
    else:
        steps = [ln.strip() for ln in str(raw_steps).splitlines() if ln.strip()]
    cid = (data.get("id") or "").strip()
    if "parts" in data or cid not in kg.causes:
        parts = [str(p).strip() for p in (data.get("parts") or []) if str(p).strip() and str(p).strip() in kg.parts]
    else:
        parts = list(kg.causes[cid].get("parts") or [])
    raw_prob = data.get("prob")
    try:
        prob_val = 0.1 if raw_prob in (None, "") else float(raw_prob)
    except (TypeError, ValueError):
        return jsonify({"error": "先验概率格式不正确，需为 0~1 数字"}), 400
    if prob_val != prob_val:
        return jsonify({"error": "先验概率格式不正确，需为 0~1 数字"}), 400
    fields = {
        "name": name,
        "cost": (data.get("cost") or "中").strip(),
        "risk": (data.get("risk") or "中").strip(),
        "prob": min(max(prob_val, 0.0), 1.0),
        "check_steps": steps,
        "parts": parts,
    }
    if cid and cid in kg.causes:
        kg.causes[cid].update(fields)
        if cid not in kg.faults[fault_id]["causes"]:
            for f_obj in kg.faults.values():
                if cid in f_obj["causes"]:
                    f_obj["causes"].remove(cid)
            kg.faults[fault_id]["causes"].append(cid)
        action = f"更新诱因节点 {name}"
    else:
        cid = kg.add_cause(fault_id, name, steps, fields["cost"], fields["risk"], fields["prob"], parts)
        action = f"新增诱因节点 {name}"
    ver = _kg_log(action)
    return jsonify({"ok": True, "id": cid, "version": ver})


@app.post("/api/kg/cause/delete")
@require_admin
def kg_cause_delete():
    data = request.get_json(force=True)
    cid = (data.get("id") or "").strip()
    kg = _shared_knowledge()[0]
    if cid not in kg.causes:
        return jsonify({"error": f"未找到诱因 {cid}"}), 404
    name = kg.causes[cid]["name"]
    for f in kg.faults.values():
        if cid in f["causes"]:
            f["causes"].remove(cid)
    del kg.causes[cid]
    ver = _kg_log(f"删除诱因节点 {name}")
    return jsonify({"ok": True, "version": ver})


@app.post("/api/kg/part/save")
@require_admin
def kg_part_save():
    data = request.get_json(force=True)
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "备件名称不能为空"}), 400
    kg = _shared_knowledge()[0]
    pid = (data.get("id") or "").strip()
    raw_stock = data.get("stock")
    try:
        stock_val = max(0, int(0 if raw_stock in (None, "") else raw_stock))
    except (TypeError, ValueError):
        return jsonify({"error": "库存数量需为非负整数"}), 400
    fields = {
        "name": name,
        "model": (data.get("model") or "以实物铭牌为准").strip(),
        "price_note": (data.get("price_note") or "").strip(),
        "stock": stock_val,
    }
    if pid and pid in kg.parts:
        kg.parts[pid].update(fields)
        action = f"更新备件节点 {name}"
    else:
        pid = next_seq_id("P_CUSTOM_", kg.parts.keys())
        kg.parts[pid] = fields
        action = f"新增备件节点 {name}"
    ver = _kg_log(action)
    return jsonify({"ok": True, "id": pid, "version": ver})


@app.post("/api/kg/part/delete")
@require_admin
def kg_part_delete():
    data = request.get_json(force=True)
    pid = (data.get("id") or "").strip()
    kg = _shared_knowledge()[0]
    if pid not in kg.parts:
        return jsonify({"error": f"未找到备件 {pid}"}), 404
    name = kg.parts[pid]["name"]
    del kg.parts[pid]
    for c in kg.causes.values():
        if pid in c.get("parts", []):
            c["parts"].remove(pid)
    ver = _kg_log(f"删除备件节点 {name}")
    return jsonify({"ok": True, "version": ver})


@app.get("/api/kg/versions")
def kg_versions():
    return jsonify(_read_json(STATE_DIR / "kg_versions.json", []))


@app.get("/api/kg/docs")
def kg_docs():
    return jsonify(_read_json(STATE_DIR / "kg_docs.json", {"docs": []})["docs"])


@app.post("/api/kg/docs/upload")
@require_admin
def kg_docs_upload():
    """上传故障相关图纸 / 维修文档并登记关联故障节点。"""
    f = request.files.get("file")
    fault_id = (request.form.get("fault_id") or "").strip()
    kg = _shared_knowledge()[0]
    if not f or not f.filename:
        return jsonify({"error": "未收到文件"}), 400
    if fault_id not in kg.faults:
        return jsonify({"error": "请先选择关联故障"}), 400
    ext = Path(f.filename).suffix.lower()[:8]
    if ext not in ALLOWED_UPLOAD_EXTS:
        return jsonify({"error": f"不支持的文件类型：{ext or '无扩展名'}"}), 400
    name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(3)}{ext}"
    f.save(UPLOAD_DIR / name)
    docs = _read_json(STATE_DIR / "kg_docs.json", {"docs": []})["docs"]
    doc = {
        "id": f"D-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "fault_id": fault_id, "fault_name": kg.faults[fault_id]["name"],
        "name": f.filename, "file": name,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    docs.insert(0, doc)
    _write_json(STATE_DIR / "kg_docs.json", {"docs": docs})
    return jsonify({"ok": True, "doc": doc, "url": f"/uploads/{name}"})


@app.post("/api/kg/docs/delete")
@require_admin
def kg_docs_delete():
    data = request.get_json(force=True)
    did = (data.get("id") or "").strip()
    docs = _read_json(STATE_DIR / "kg_docs.json", {"docs": []})["docs"]
    doc = next((d for d in docs if d["id"] == did), None)
    if not doc:
        return jsonify({"error": f"未找到文档 {did}"}), 404
    try:
        (UPLOAD_DIR / doc["file"]).unlink()
    except OSError:
        pass
    _write_json(STATE_DIR / "kg_docs.json", {"docs": [d for d in docs if d["id"] != did]})
    return jsonify({"ok": True})


@app.post("/api/kg/import")
@require_admin
def kg_import():
    """Excel/CSV 批量导入故障案例。

    列：设备 故障名称 报警码 故障现象 严重度 诱因 排查步骤(|分隔) 成本 风险 先验概率 备件(|分隔) 标签
    同一(设备,故障名称)合并为一个故障节点；同名诱因去重；备件按名称匹配或新建。
    """
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "未收到文件"}), 400
    rows: list[dict] = []
    if f.filename.lower().endswith(".csv"):
        text = f.read().decode("utf-8-sig", errors="replace")
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        try:
            import openpyxl  # noqa: PLC0415 - 按需加载
        except ImportError:
            return jsonify({"error": "服务端缺少 openpyxl，无法解析 xlsx"}), 500
        try:
            wb = openpyxl.load_workbook(io.BytesIO(f.read()), read_only=True)
            ws = wb.active
            it = ws.iter_rows(values_only=True)
            header = [str(c or "").strip() for c in next(it, [])]
            rows = [dict(zip(header, r)) for r in it if any(c is not None for c in r)]
        except Exception:  # noqa: BLE001 - 非法文件格式返回 400 提示
            return jsonify({"error": "文件格式无法解析，请上传有效的 .xlsx 或 UTF-8 .csv 文件"}), 400
    if not rows:
        return jsonify({"error": "文件中没有数据行"}), 400

    kg = _shared_knowledge()[0]
    added_f, added_c, skipped = 0, 0, 0
    for row in rows:
        get = lambda k: str(row.get(k) or "").strip()  # noqa: E731
        fault_name, cause_name = get("故障名称"), get("诱因")
        if not fault_name:
            skipped += 1
            continue
        default_dev = ((kg.data.get("meta") or {}).get("devices") or ["VMC850"])[0]
        device = get("设备") or default_dev
        _ensure_meta_device(kg, device)
        fid = next((k for k, v in kg.faults.items()
                    if v["name"] == fault_name and v.get("device") == device), None)
        if not fid:
            fid = next_seq_id("F_CUSTOM_", kg.faults.keys())
            fault = {
                "name": fault_name, "device": device,
                "alarm_codes": _split_codes(get("报警码")),
                "phenomenon": get("故障现象"), "severity": get("严重度") or "中",
                "risk_note": "", "causes": [],
            }
            tags = _split_codes(get("标签"))
            if tags:
                fault["tags"] = tags
            kg.faults[fid] = fault
            added_f += 1
        if not cause_name:
            continue
        if kg.find_cause_by_name(fid, cause_name):
            skipped += 1
            continue
        steps = [s.strip() for s in get("排查步骤").split("|") if s.strip()]
        part_ids = []
        for pname in [s.strip() for s in get("备件").split("|") if s.strip()]:
            pid = next((k for k, v in kg.parts.items() if v["name"] == pname), None)
            if not pid:
                pid = next_seq_id("P_CUSTOM_", kg.parts.keys())
                kg.parts[pid] = {"name": pname, "model": "以实物铭牌为准", "price_note": "", "stock": 0}
            part_ids.append(pid)
        try:
            prob = min(max(float(get("先验概率") or 0.1), 0.0), 1.0)
        except ValueError:
            prob = 0.1
        kg.add_cause(fid, cause_name, steps, get("成本") or "中", get("风险") or "中",
                     prob, part_ids, source=f"Excel导入 {datetime.now().strftime('%Y-%m-%d')}")
        added_c += 1
    if added_f or added_c:
        ver = _kg_log(f"Excel批量导入：新增 {added_f} 个故障、{added_c} 条诱因")
    else:
        ver = kg.data["meta"]["version"]
    return jsonify({"ok": True, "added_faults": added_f, "added_causes": added_c,
                    "skipped": skipped, "version": ver})


if __name__ == "__main__":
    # threaded=True + 会话级锁：多用户并发访问互不阻塞
    # HF Spaces 等容器环境通过 PORT 环境变量注入端口，并需监听 0.0.0.0
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, threaded=True)
