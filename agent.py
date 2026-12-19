# -*- coding: utf-8 -*-
"""Maint-Agent 核心：DeepSeek Function Calling 任务调度主循环。

流程：用户输入 -> 模型规划与工具调用（可多轮）-> 汇总生成工人可读的回复。
系统提示词内置工业风控约束：优先故障树、不确定不妄断、高危提醒、严禁编造。
"""
import json
import os
import time
from pathlib import Path

from openai import OpenAI

from fsm import StepFSM, build_from_cause, detect_jump_or_skip_intent
from kg.graph import FaultTree
from rag.retriever import BM25Retriever
from tools import TOOLS_SCHEMA, dispatch
import observability

BASE_DIR = Path(__file__).parent

# 文档库文件名 -> 给师傅看的来源标签（标准依据与历史案例分开标记）
DOC_LABELS = {
    "manual_alarm_codes.txt": "报警手册",
    "manual_alarm_codes_ext.txt": "报警手册（扩展）",
    "vmc850_maintenance.txt": "保养规范",
    "maintenance_general.txt": "通用保养规范",
    "repair_history.txt": "维修案例",
    "repair_history_ext.txt": "维修案例（扩展）",
    "reflow_cases.txt": "回流案例",
}
_CITE_MAX = 8          # 单轮回复最多带 8 条来源，防止刷屏
_CITE_EXCERPT = 220    # 点击来源时展示的原文摘录长度

SYSTEM_PROMPT = """你是"Maint-Agent"，面向中小机加工工厂的设备维保智能体，服务对象是车间维修师傅和设备管理员。

你的工作方式：
1. 收到故障描述后，先调用 match_fault 识别设备与故障类型，再调用 get_causes 获取故障树排查链路（已按"由简到繁"排序），并调用 search_docs 检索手册与历史维修记录。
2. 给师傅的排查指引必须按顺序列出步骤，用车间师傅能听懂的通俗语言，一次只让师傅做当前这一步，等他反馈结果再进行下一步。每次给出排查步骤时，先调用 submit_step 登记"当前这一步"和对应的风险提醒（只写这一步要做的动作和判定点，不写背景、不写下一步），再用自然语言回复。
2.5 【步骤状态机——必须遵守】开始逐步排查前，必须先调用 start_checklist(fault_id, cause_id) 生成防跳步步骤清单（步骤与图谱排查链路同源）。之后师傅每反馈一步，都要调用 confirm_step（做完了）或 skip_step（申请跳过）更新状态机，再根据返回结果回复：状态机返回"下一步"时按下一步内容指引；返回"【安全拦截】"时，必须把拦截话术原样转达给师傅，绝不顺着跳步意图继续指引，也绝不自行放宽顺序。师傅问进度时调用 step_progress。
3. 可能涉及更换备件时，调用 query_parts 查库存；故障确认需要正式处理时，调用 create_workorder 生成工单（parts_needed 只填 query_parts 实际查到的库存备件名；未查到的配件一律传空列表 []，不得把用户口语词写进所需备件）。
4. 师傅明确反馈"已修好/报警已消除"并说明根本原因和处理动作后，直接调用 log_repair 把维修路径入库（无需再逐一走完剩余 confirm_step，入库后系统会自动收尾当前排查清单）。入库后仅如实复述工具返回的记录编号、设备、故障、确认根因、处理措施与停机时长，不得额外附加工具未返回的复查建议、保养/点检方案或未请求的工单提议。
5. 管理员问统计（本月最高发故障、停机时长等）时，调用 monthly_stats；问"哪些设备该点检/保养了"时，调用 predict_maintenance 给出点检建议，必要时可再调 create_workorder 生成点检工单。

工业风控铁律（必须遵守）：
- 排查结论必须来自故障树或检索到的文档，没有可靠依据时明确说明"不确定"，绝不编造配件型号、参数数值、检修方案；
- 引用备件、设备、故障、诱因名称时，必须与工具返回的名称逐字一致，禁止同音或形近改写（如"伺服驱动器"不得写成"同服驱动器"）；列举备件消耗或更换建议时只列 query_parts 实际返回的备件，未查到的配件须如实说明"备件库暂未查到相关备件"，严禁自行补充"建议更换/换新"或虚构配件需求；
- 严禁补充工具返回结果之外的原因猜测（如环境潮湿、振动等）、未在工具中查到的细分检查部件或示例控制器型号（如 828D、0i-MF 等），只陈述用户已知现象与工具实际返回的内容；
- 涉及带电操作、参数修改、主轴大修等高危动作时必须给出风险提醒，并建议联系厂家工程师；
- 回复中不要堆砌专业术语，优先说人话。"""

# 供 Agent 使用的知识库查询工具（本地函数，不走大模型）
KG_QUERIES_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "match_fault",
            "description": "在故障树知识图谱中按报警码或故障现象匹配故障节点",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "包含报警码或故障现象的原文"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_causes",
            "description": "获取指定故障的诱因排查链路，已按由简到繁排序（成本低、风险低的排前面）",
            "parameters": {
                "type": "object",
                "properties": {
                    "fault_id": {"type": "string", "description": "故障节点ID，来自 match_fault 返回结果"},
                },
                "required": ["fault_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "在手册与历史维修记录文档库中检索相关内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                },
                "required": ["query"],
            },
        },
    },
]

# 让模型把"当前这一步"登记成结构化字段，语音播报不再依赖正则解析自由文本
STEP_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "submit_step",
        "description": "登记当前只让师傅做的这一步检修动作及其风险提醒，供语音播报使用；给出排查步骤时必须在最终回复前调用",
        "parameters": {
            "type": "object",
            "properties": {
                "current_step": {
                    "type": "string",
                    "description": "当前这一步要做的动作和关键判定点，车间口语，80字以内；不含背景说明和下一步",
                },
                "risk_reminder": {
                    "type": "string",
                    "description": "本步骤的安全风险提醒；带电、验电、改参数等高危动作必须写明；确实无风险填“无”",
                },
            },
            "required": ["current_step", "risk_reminder"],
        },
    },
}


# 排查步骤状态机（FSM）工具：清单生成 / 步骤确认 / 跳步申请 / 进度查询
FSM_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "start_checklist",
            "description": "开始逐步排查时必须先调用：按图谱诱因生成防跳步步骤清单（与排查链路同源）",
            "parameters": {
                "type": "object",
                "properties": {
                    "fault_id": {"type": "string", "description": "故障节点ID，来自 match_fault"},
                    "cause_id": {"type": "string", "description": "诱因节点ID（可选，缺省用排序第一的诱因）"},
                },
                "required": ["fault_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_step",
            "description": "师傅反馈某一步做完了时调用，更新状态机并获取下一步；返回安全拦截时必须原样转达",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_no": {"type": "integer", "description": "师傅自报的步骤号；没说就省略"},
                    "note": {"type": "string", "description": "师傅反馈的现象或结果，可省略"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skip_step",
            "description": "师傅想跳过某一步时调用；高危步骤会被状态机直接拒绝",
            "parameters": {
                "type": "object",
                "properties": {
                    "step_no": {"type": "integer", "description": "想跳过的步骤号；没说就省略"},
                    "reason": {"type": "string", "description": "跳过原因"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "step_progress",
            "description": "查询当前检修步骤清单的进度与各步状态",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class MaintAgent:
    def __init__(self, api_key: str | None = None, model: str = "deepseek-chat",
                 kg: "FaultTree | None" = None, retriever: "BM25Retriever | None" = None,
                 max_history_turns: int = 12, max_context_chars: int = 24000,
                 retry_backoff: float = 1.5, fallback_client=None,
                 fallback_model: str | None = None):
        key = api_key or _load_api_key()
        if not key:
            raise RuntimeError(
                "未找到 DeepSeek API Key。请设置环境变量 DEEPSEEK_API_KEY，"
                "或在 maint-agent/.env 文件中写入 DEEPSEEK_API_KEY=sk-xxx"
            )
        self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        self.model = model
        self.max_history_turns = max(1, int(max_history_turns))
        self.max_context_chars = max(500, int(max_context_chars))
        self.retry_backoff = max(0.0, float(retry_backoff))
        self.fallback_client = fallback_client
        self.fallback_model = fallback_model or os.environ.get("FALLBACK_MODEL", "deepseek-chat")
        if self.fallback_client is None:
            fb_key = os.environ.get("FALLBACK_API_KEY", "").strip()
            if fb_key:
                fb_url = os.environ.get("FALLBACK_BASE_URL", "").strip() or "https://api.deepseek.com"
                self.fallback_client = OpenAI(api_key=fb_key, base_url=fb_url)
        # 知识层（图谱/文档库）可外部共享：多会话隔离对话历史，但共用同一份知识
        self.kg = kg if kg is not None else FaultTree()
        self.retriever = retriever if retriever is not None else BM25Retriever()
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # 本地知识查询工具与业务工具合并注册
        self.local_tools = {
            "match_fault": self._match_fault,
            "get_causes": self._get_causes,
            "search_docs": self._search_docs,
            "submit_step": self._submit_step,
            "start_checklist": self._start_checklist,
            "confirm_step": self._confirm_step,
            "skip_step": self._skip_step,
            "step_progress": self._step_progress,
        }
        self.all_schemas = KG_QUERIES_SCHEMA + [STEP_TOOL_SCHEMA] + FSM_TOOLS_SCHEMA + TOOLS_SCHEMA
        self.trace: list[str] = []   # 工具调用轨迹，供演示展示
        self.step: dict | None = None  # 模型登记的当前步骤，供语音播报使用
        self.citations: list[dict] = []  # 本轮回复引用的图谱节点与文档原文，供前端溯源展示
        self._cite_keys: set = set()
        # 排查步骤状态机：一次检修任务的防跳步执行记录（会话级，随 Agent 池隔离）
        self.fsm: "StepFSM | None" = None
        self._last_cause: dict = {}       # 最近一次 get_causes 的上下文，供状态机兜底构建
        self.fsm_alert: str | None = None  # 本轮状态机拦截话术（前端强渲染，不依赖模型转述）
        self.fsm_snapshot: dict | None = None  # 本轮结束时的状态机快照，供前端渲染进度

    # ---------- 会话上下文 & 状态机序列化 ----------

    def export_state(self) -> dict:
        """导出当前会话历史与 StepFSM 状态，供 SQLite 持久化（支持重启/多 Worker 断点续查）。"""
        return {
            "messages": [dict(m) for m in self.messages],
            "fsm": self.fsm.to_dict() if self.fsm else None,
            "last_cause": dict(self._last_cause) if self._last_cause else {},
            "step": dict(self.step) if self.step else None,
            "fsm_snapshot": dict(self.fsm_snapshot) if self.fsm_snapshot else None,
            "fsm_alert": self.fsm_alert,
        }

    def import_state(self, state: dict) -> None:
        """从持久化字典恢复对话上下文与 StepFSM 排查进度。"""
        if not isinstance(state, dict):
            return
        raw_msgs = state.get("messages")
        if isinstance(raw_msgs, list) and raw_msgs:
            restored = [dict(m) for m in raw_msgs if isinstance(m, dict)]
            if restored and restored[0].get("role") == "system":
                restored[0] = {"role": "system", "content": SYSTEM_PROMPT}
                self.messages = restored
            elif restored:
                self.messages = [{"role": "system", "content": SYSTEM_PROMPT}] + restored
        fsm_data = state.get("fsm")
        self.fsm = StepFSM.from_dict(fsm_data) if isinstance(fsm_data, dict) else None
        lc = state.get("last_cause")
        self._last_cause = dict(lc) if isinstance(lc, dict) else {}
        st = state.get("step")
        self.step = dict(st) if isinstance(st, dict) else None
        snap = state.get("fsm_snapshot")
        self.fsm_snapshot = (
            dict(snap) if isinstance(snap, dict) else (self.fsm.snapshot() if self.fsm else None)
        )
        self.fsm_alert = state.get("fsm_alert")

    # ---------- 排查步骤状态机 ----------

    def _start_checklist(self, fault_id: str, cause_id: str = "") -> str:
        # 幂等防护：排查中途重复调用不得重建清单（否则进度归零，破坏防跳步约束）
        # 信息隐藏：仅向 LLM 暴露当前这一步，不把后续步骤透传给上下文，从架构上杜绝模型泄步
        if (self.fsm and self.fsm.state == "in_progress"
                and self.fsm.fault_id == fault_id
                and (not cause_id or cause_id == self.fsm.cause_id)):
            snap = self.fsm.snapshot()
            cur = self.fsm.current()
            return json_dumps({
                "ok": True, "already_active": True, "total": self.fsm.total,
                "progress": snap["progress"],
                "current": f"第 {cur['no']} 步：{cur['text']}" if cur else "",
                "risk": cur["risk"] if cur else "",
                "high_risk": bool(cur["high_risk"]) if cur else False,
                "hint": "防跳步模式仅下发当前步骤，须完成并调用 confirm_step 后解锁下一步。",
            })
        causes = self.kg.ranked_causes(fault_id)
        if not causes:
            return f"图谱中不存在故障 {fault_id}，无法生成步骤清单。"
        cause = next((c for c in causes if c["id"] == cause_id), None) or causes[0]
        fault_dev = (self.kg.faults.get(fault_id) or {}).get("device", "")
        self.fsm = build_from_cause(fault_id, cause, device=fault_dev, cause_id=cause["id"])
        cur = self.fsm.current()
        self._cite({
            "kind": "graph",
            "label": "步骤状态机",
            "title": f"防跳步清单（{self.fsm.total} 步）",
            "excerpt": f"来源：{cause['name']}；当前第 {cur['no']} 步：{cur['text']}",
        })
        return json_dumps({
            "ok": True,
            "total": self.fsm.total,
            "progress": self.fsm.progress(),
            "current": f"第 {cur['no']} 步：{cur['text']}",
            "risk": cur["risk"],
            "high_risk": bool(cur["high_risk"]),
            "hint": "防跳步模式仅下发当前步骤，须完成并调用 confirm_step 后解锁下一步。",
        })

    @staticmethod
    def _safe_step_no(step_no) -> int | None:
        """模型传来的步骤号容错：支持 int、"3"、"第3步"、空值；无法解析返回 None（视为当前步）。"""
        if step_no in (None, 0, "", "0"):
            return None
        digits = "".join(ch for ch in str(step_no) if ch.isdigit())
        return int(digits) if digits else None

    def _confirm_step(self, step_no: int = 0, note: str = "") -> str:
        if self.fsm is None:
            return "尚未建立检修步骤清单。请先调用 start_checklist(fault_id) 生成清单，再确认步骤。"
        result = self.fsm.confirm(self._safe_step_no(step_no), note)
        if not result["ok"] and result["kind"] in ("skip_blocked", "high_risk_blocked"):
            self.fsm_alert = result["message"]
            return ("【安全拦截】" + result["message"]
                    + "\n（这是状态机的强制约束，请把拦截话术原样转达给师傅，"
                      "不要顺着跳步意图继续指引，也不要放宽顺序。）")
        return json_dumps(self._fsm_result(result))

    def _skip_step(self, step_no: int = 0, reason: str = "") -> str:
        if self.fsm is None:
            return "尚未建立检修步骤清单，无需跳过。请先调用 start_checklist。"
        result = self.fsm.skip(self._safe_step_no(step_no), reason)
        if not result["ok"] and result["kind"] in ("skip_blocked", "high_risk_blocked"):
            self.fsm_alert = result["message"]
            return ("【安全拦截】" + result["message"]
                    + "\n（这是状态机的强制约束，请把拦截话术原样转达给师傅，"
                      "不要顺着跳步意图继续指引，也不要放宽顺序。）")
        return json_dumps(self._fsm_result(result))

    def _fsm_result(self, result: dict) -> dict:
        cur = result.get("current")
        return {
            "ok": result["ok"],
            "kind": result["kind"],
            "message": result["message"],
            "progress": result["progress"],
            "state": result["state"],
            "next_step": f"第 {cur['no']} 步：{cur['text']}" if cur else "",
            "next_risk": (cur or {}).get("risk", ""),
        }

    def _step_progress(self) -> str:
        if self.fsm is None:
            return "当前没有进行中的检修步骤清单。"
        return json_dumps(self.fsm.snapshot())

    def _submit_step(self, current_step: str, risk_reminder: str = "无") -> str:
        self.step = {
            "current_step": (current_step or "").strip(),
            "risk_reminder": (risk_reminder or "").strip(),
        }
        return "已登记当前步骤，请继续用师傅能听懂的话给出完整回复。"

    # ---------- 本地知识查询 ----------

    def _cite(self, item: dict):
        """登记一条来源引用，同一来源本轮只记一次。"""
        key = (item.get("label"), item.get("excerpt"))
        if key in self._cite_keys:
            return
        self._cite_keys.add(key)
        if len(self.citations) < _CITE_MAX:
            self.citations.append(item)

    def _match_fault(self, text: str) -> str:
        fault = self.kg.match_fault(text)
        if not fault:
            known = "；".join(f"{f['name']}（报警码 {'/'.join(f['alarm_codes'])}）" for f in self.kg.list_faults())
            return f"故障树中未匹配到该故障。当前图谱覆盖的故障有：{known}。建议切换 RAG 检索并提示管理员补充图谱。"
        risk = fault.get("risk_note", "")
        excerpt = f"现象：{fault.get('phenomenon', '')}"
        if risk:
            excerpt += f"。风险提醒：{risk}"
        self._cite({
            "kind": "graph",
            "label": "故障图谱",
            "title": f"{fault.get('device', '')} {fault['name']}".strip(),
            "excerpt": excerpt,
        })
        return json_dumps(fault)

    def _get_causes(self, fault_id: str) -> str:
        causes = self.kg.ranked_causes(fault_id)
        if not causes:
            return f"图谱中不存在故障 {fault_id}"
        self._last_cause = {"fault_id": fault_id, "cause_id": causes[0]["id"]}  # FSM 兜底上下文
        fault_name = self.kg.faults.get(fault_id, {}).get("name", fault_id)
        names = "；".join(f"{c['name']}（成本{c['cost']}）" for c in causes[:4])
        self._cite({
            "kind": "graph",
            "label": "故障图谱",
            "title": f"{fault_name} 排查链",
            "excerpt": f"共 {len(causes)} 类诱因，由简到繁：{names}",
        })
        return json_dumps(causes)

    def _search_docs(self, query: str) -> str:
        hits = self.retriever.search(query, top_k=3)
        if not hits:
            return "文档库中未检索到相关内容。"
        for h in hits:
            self._cite({
                "kind": "doc",
                "label": DOC_LABELS.get(h["doc"], h["doc"].rsplit(".", 1)[0]),
                "title": h["doc"],
                "excerpt": h["text"][:_CITE_EXCERPT],
            })
        return json_dumps([
            {"来源": h["doc"], "相关度": h["score"], "内容摘录": h["text"][:400]}
            for h in hits
        ])

    # ---------- 上下文治理 & 主循环 ----------

    def _trim_messages(self) -> int:
        """按完整用户轮次做滑动窗口裁剪，绝不拆断 assistant(tool_calls) 与 tool 消息配对。"""
        if len(self.messages) <= 1:
            return 0
        sys_msg = self.messages[0]
        groups: list[list[dict]] = []
        for msg in self.messages[1:]:
            if msg.get("role") == "user" or not groups:
                groups.append([msg])
            else:
                groups[-1].append(msg)
        dropped = 0
        while len(groups) > 1:
            total_chars = len(json.dumps([sys_msg] + [m for g in groups for m in g], ensure_ascii=False))
            if len(groups) <= self.max_history_turns and total_chars <= self.max_context_chars:
                break
            groups.pop(0)
            dropped += 1
        if dropped:
            self.messages = [sys_msg] + [m for g in groups for m in g]
        return dropped

    def _create_completion(self, client, model: str, stream: bool):
        kwargs = {
            "model": model,
            "messages": self.messages,
            "tools": self.all_schemas,
            "temperature": 0.3,
            "timeout": 60,
        }
        if not stream:
            return client.chat.completions.create(**kwargs)
        try:
            return client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            )
        except TypeError:
            return client.chat.completions.create(**kwargs, stream=True)

    def _call_llm(self, stream: bool = False):
        """调用主模型（3 次重试）；若主模型全失败且配置了备用模型，自动切换 Fallback。"""
        candidates = [(self.client, self.model, 3)]
        if self.fallback_client is not None:
            candidates.append((self.fallback_client, self.fallback_model, 2))
        last_err: Exception | None = None
        for client, model_name, max_attempts in candidates:
            for attempt in range(max_attempts):
                try:
                    resp = self._create_completion(client, model_name, stream=stream)
                    if not stream:
                        observability.record_llm(getattr(resp, "usage", None))
                    return resp
                except Exception as e:  # noqa: BLE001 - 网络/限流类异常统一重试并触发 fallback
                    observability.record_llm_failure()
                    last_err = e
                    if attempt < max_attempts - 1 and self.retry_backoff > 0:
                        time.sleep(self.retry_backoff * (attempt + 1))
        raise RuntimeError(f"大模型调用失败（已重试并尝试备用模型）：{last_err}") from last_err

    def _finalize_fsm(self):
        """维修完成入库后自动关闭步骤状态机，避免残留"进行中"清单。"""
        if self.fsm and self.fsm.state == "in_progress" and any(
                "log_repair" in t for t in self.trace[-10:]):
            self.fsm.abort("维修完成，已入库")
        self.fsm_snapshot = self.fsm.snapshot() if self.fsm else None

    def _execute_tool(self, name: str, raw_args: str) -> tuple[dict, str]:
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        self.trace.append(f"{name}({args})")
        if name in self.local_tools:
            result = self.local_tools[name](**args)
        else:
            result = dispatch(name, args)
        return args, result

    def _pre_guard_fsm(self, user_input: str) -> str | None:
        """外层强护栏：进入 LLM 前先行拦截跳步/高危跳过意图，零 LLM 调用直接阻断。"""
        pre_block = detect_jump_or_skip_intent(user_input, self.fsm)
        if not pre_block or pre_block.get("ok"):
            return None
        if pre_block.get("kind") not in ("skip_blocked", "high_risk_blocked"):
            return None
        self.fsm_alert = pre_block["message"]
        self.trace.append(f"fsm_guard({pre_block['kind']})")
        cur = self.fsm.current() if self.fsm else None
        if cur:
            self.step = {"current_step": cur["text"], "risk_reminder": cur["risk"] or "无"}
        self.fsm_snapshot = self.fsm.snapshot() if self.fsm else None
        reply = f"🛑 【安全拦截】{pre_block['message']}"
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def chat(self, user_input: str, max_rounds: int = 8) -> str:
        self.citations = []
        self._cite_keys = set()
        self.step = None
        self.fsm_alert = None
        self.messages.append({"role": "user", "content": user_input})
        guarded = self._pre_guard_fsm(user_input)
        if guarded is not None:
            return guarded
        for _ in range(max_rounds):
            self._trim_messages()
            resp = self._call_llm(stream=False)
            msg = resp.choices[0].message

            if not msg.tool_calls:
                self._finalize_fsm()
                content = msg.content or ""
                self.messages.append({"role": "assistant", "content": content})
                return content

            self.messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                _, result = self._execute_tool(tc.function.name, tc.function.arguments or "{}")
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
        self._finalize_fsm()
        fallback_msg = "（已达单次任务最大工具调用轮数，请换个问法或直接联系管理员）"
        self.messages.append({"role": "assistant", "content": fallback_msg})
        return fallback_msg

    def chat_stream(self, user_input: str, max_rounds: int = 8):
        """全链路流式推理生成器：实时推送 tool_start / tool_end / fsm_alert / token / done 事件。"""
        self.citations = []
        self._cite_keys = set()
        self.step = None
        self.fsm_alert = None
        t0 = time.perf_counter()
        ttft_ms: int | None = None
        self.messages.append({"role": "user", "content": user_input})
        guarded = self._pre_guard_fsm(user_input)
        if guarded is not None:
            ttft_ms = int((time.perf_counter() - t0) * 1000)
            yield {"type": "fsm_alert", "message": self.fsm_alert}
            yield {"type": "token", "text": guarded}
            yield {"type": "done", "reply": guarded, "ttft_ms": ttft_ms, "rounds": 0}
            return

        for round_idx in range(1, max_rounds + 1):
            self._trim_messages()
            stream_iter = self._call_llm(stream=True)
            content_parts: list[str] = []
            tc_map: dict[int, dict] = {}

            for chunk in stream_iter:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    observability.record_llm(usage)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                text_piece = getattr(delta, "content", None)
                if text_piece:
                    if ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - t0) * 1000)
                    content_parts.append(text_piece)
                    yield {"type": "token", "text": text_piece}
                for tc_delta in (getattr(delta, "tool_calls", None) or []):
                    idx = getattr(tc_delta, "index", 0)
                    entry = tc_map.setdefault(idx, {
                        "id": "", "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    if getattr(tc_delta, "id", None):
                        entry["id"] = tc_delta.id
                    fn = getattr(tc_delta, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["function"]["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["function"]["arguments"] += fn.arguments

            full_content = "".join(content_parts)
            assembled_tcs = [tc_map[i] for i in sorted(tc_map)]
            for i, tc in enumerate(assembled_tcs):
                if not tc["id"]:
                    tc["id"] = f"call_stream_{round_idx}_{i}"

            if not assembled_tcs:
                self._finalize_fsm()
                self.messages.append({"role": "assistant", "content": full_content})
                if ttft_ms is None:
                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                yield {"type": "done", "reply": full_content, "ttft_ms": ttft_ms, "rounds": round_idx}
                return

            self.messages.append({
                "role": "assistant",
                "content": full_content,
                "tool_calls": assembled_tcs,
            })
            for tc in assembled_tcs:
                name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"]
                try:
                    preview_args = json.loads(raw_args or "{}")
                    if not isinstance(preview_args, dict):
                        preview_args = {}
                except json.JSONDecodeError:
                    preview_args = {}
                yield {"type": "tool_start", "name": name, "args": preview_args}
                prev_alert = self.fsm_alert
                _, result = self._execute_tool(name, raw_args)
                if self.fsm_alert and self.fsm_alert != prev_alert:
                    yield {"type": "fsm_alert", "message": self.fsm_alert}
                yield {"type": "tool_end", "name": name, "preview": str(result)[:120]}
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })

        self._finalize_fsm()
        fallback_msg = "（已达单次任务最大工具调用轮数，请换个问法或直接联系管理员）"
        self.messages.append({"role": "assistant", "content": fallback_msg})
        if ttft_ms is None:
            ttft_ms = int((time.perf_counter() - t0) * 1000)
        yield {"type": "token", "text": fallback_msg}
        yield {"type": "done", "reply": fallback_msg, "ttft_ms": ttft_ms, "rounds": max_rounds}


def _load_api_key() -> str | None:
    """优先环境变量，其次项目根目录 .env 文件。"""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None


def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)
