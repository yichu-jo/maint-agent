# -*- coding: utf-8 -*-
"""排查步骤状态机（FSM）：把"一次只给一步"从提示词自觉升级为有状态机的强制约束。

为什么需要它
------------
排查指引由大模型生成，仅靠提示词要求"一次只给一步"，工人说"我直接把传感器换了"时
模型可能顺着带过去，跳过前面的断电验电。工业现场跳步的代价是人身事故，必须由代码兜底。

核心不变式
----------
1. 任何时刻只有一步处于 current，其余为 pending / done / skipped；
2. 只能确认 current 这一步——确认后面的步骤一律判定为"跳步"并拒绝；
3. 含高危动作（断电、验电、开盖、改参数…）的步骤不允许跳过，只能完成或显式中止；
4. 所有状态迁移写入 history，可追溯、可回放。

状态流转
--------
    pending ──推进──> current ──确认──> done
                          └──跳过（仅低危）──> skipped
    会话级：in_progress ──全部完成──> done ／ ──中止──> aborted
"""
import re
import time
import uuid

# 步骤状态
STEP_PENDING = "pending"
STEP_CURRENT = "current"
STEP_DONE = "done"
STEP_SKIPPED = "skipped"

# 会话状态
STATE_IN_PROGRESS = "in_progress"
STATE_DONE = "done"
STATE_ABORTED = "aborted"

# 高危动作词：命中即判定该步骤不可跳过（安全规则引擎的第一道闸门）
HIGH_RISK_WORDS = (
    "断电", "验电", "带电", "高压", "开盖", "拆卸", "拆开", "短接",
    "改参数", "修改参数", "主轴大修", "挂牌", "上锁", "泄压", "接地",
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _new_id() -> str:
    return "S-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6]


def is_high_risk(text: str) -> bool:
    return any(word in (text or "") for word in HIGH_RISK_WORDS)


def infer_risk(text: str) -> str:
    """从步骤文本推断风险提示，供播报与前端高亮使用。"""
    hits = [w for w in HIGH_RISK_WORDS if w in (text or "")]
    if not hits:
        return ""
    return f"涉及{'、'.join(dict.fromkeys(hits))}，务必按规程操作并做好防护"


class StepFSM:
    """单个检修任务的步骤状态机。纯逻辑、无 IO、可序列化，便于单测与持久化。"""

    def __init__(self, fault_id: str = "", cause_id: str = "",
                 steps: list | None = None, device: str = "", session_id: str = ""):
        self.session_id = session_id or _new_id()
        self.fault_id = fault_id
        self.cause_id = cause_id
        self.device = device
        self.steps: list[dict] = []
        for i, raw in enumerate(steps or []):
            text = raw if isinstance(raw, str) else str(raw.get("text") or "")
            risk = "" if isinstance(raw, str) else str(raw.get("risk") or "")
            text = text.strip()
            if not text:
                continue
            self.steps.append({
                "no": len(self.steps) + 1,
                "text": text,
                "risk": risk or infer_risk(text),
                "high_risk": is_high_risk(text),
                "status": STEP_PENDING,
                "note": "",
                "done_at": "",
            })
        self.cursor = 0                      # 当前步骤下标（0-based）
        self.state = STATE_IN_PROGRESS if self.steps else STATE_DONE
        if self.steps:
            self.steps[0]["status"] = STEP_CURRENT
        self.created_at = _now()
        self.updated_at = self.created_at
        self.history: list[dict] = []

    # ---------- 查询 ----------

    @property
    def total(self) -> int:
        return len(self.steps)

    def done_count(self) -> int:
        return sum(1 for s in self.steps if s["status"] in (STEP_DONE, STEP_SKIPPED))

    def progress(self) -> str:
        return f"{self.done_count()}/{self.total}" if self.total else "0/0"

    def current(self) -> dict | None:
        if self.state != STATE_IN_PROGRESS or self.cursor >= len(self.steps):
            return None
        return self.steps[self.cursor]

    def get(self, step_no: int) -> dict | None:
        if 1 <= step_no <= len(self.steps):
            return self.steps[step_no - 1]
        return None

    # ---------- 状态迁移 ----------

    def _log(self, action: str, detail: str = ""):
        self.updated_at = _now()
        self.history.append({"time": self.updated_at, "action": action, "detail": detail})

    def _advance(self):
        """把 cursor 推进到下一个 pending 步骤，越界则结束会话。"""
        self.cursor += 1
        if self.cursor >= len(self.steps):
            self.state = STATE_DONE
            self.cursor = len(self.steps)
            return
        self.steps[self.cursor]["status"] = STEP_CURRENT

    def _result(self, ok: bool, kind: str, message: str) -> dict:
        return {
            "ok": ok,
            "kind": kind,            # ok / skip_blocked / high_risk_blocked / finished / aborted / bad_index
            "message": message,
            "state": self.state,
            "progress": self.progress(),
            "current": self.current(),
        }

    def confirm(self, step_no: int | None = None, note: str = "") -> dict:
        """工人反馈"这一步做完了"。只允许确认 current 这一步。

        step_no 缺省表示确认当前步；显式传入用于校验工人自报的步号。
        """
        if self.state == STATE_ABORTED:
            return self._result(False, "aborted", "本次检修已中止，无法继续确认步骤。如需重来请重新开始。")
        if self.state == STATE_DONE:
            return self._result(False, "finished", "全部步骤已完成，可以试机验收了。")
        if self.current() is None:
            return self._result(False, "finished", "没有待确认的步骤。")

        expected = self.cursor + 1
        try:
            target = expected if step_no in (None, 0) else int(step_no)
        except (TypeError, ValueError):
            target = expected   # 步骤号无法解析时按当前步处理，不因入参崩溃

        step = self.get(target)
        if step is None:
            return self._result(False, "bad_index",
                                f"步骤号超出范围，本次共 {self.total} 步，当前应做第 {expected} 步。")
        # 幂等：已完成的步骤重复确认不再报错
        if step["status"] in (STEP_DONE, STEP_SKIPPED):
            return self._result(True, "ok",
                                f"第 {target} 步此前已处理，当前应做第 {expected} 步。")
        # 核心闸门：试图确认后续步骤 = 跳步，一律拒绝
        if target > expected:
            cur = self.current()
            return self._result(
                False, "skip_blocked",
                f"不能跳到第 {target} 步。安全规程要求按顺序执行："
                f"请先完成第 {expected} 步（{cur['text']}）"
                + (f"。注意：{cur['risk']}" if cur["risk"] else "。"),
            )
        # 确认当前步
        step["status"] = STEP_DONE
        step["note"] = (note or "").strip()[:120]
        step["done_at"] = _now()
        self._log("confirm", f"第 {target} 步完成：{step['text'][:40]}")
        self._advance()
        if self.state == STATE_DONE:
            return self._result(True, "finished",
                                f"第 {target} 步已完成，全部 {self.total} 步做完了，可以试机验收。")
        nxt = self.current()
        tail = f"下一步（第 {nxt['no']} 步）：{nxt['text']}"
        if nxt["risk"]:
            tail += f"。注意：{nxt['risk']}"
        return self._result(True, "ok", f"第 {target} 步已完成。{tail}")

    def skip(self, step_no: int | None = None, reason: str = "") -> dict:
        """跳过当前步骤。仅低危步骤允许跳过，高危步骤必须完成或中止。"""
        if self.state != STATE_IN_PROGRESS or self.current() is None:
            return self._result(False, "finished", "当前没有可跳过的步骤。")
        expected = self.cursor + 1
        try:
            target = expected if step_no in (None, 0) else int(step_no)
        except (TypeError, ValueError):
            target = expected   # 步骤号无法解析时按当前步处理，不因入参崩溃
        step = self.get(target)
        if step is None:
            return self._result(False, "bad_index", f"步骤号超出范围，当前是第 {expected} 步。")
        if target != expected:
            return self._result(False, "skip_blocked",
                                f"只能对当前步骤（第 {expected} 步）申请跳过，不能跨步操作。")
        if step["high_risk"]:
            return self._result(
                False, "high_risk_blocked",
                f"第 {target} 步属于高危操作（{step['text']}），不允许跳过。"
                f"请按规程完成这一步，或联系厂家工程师协助。",
            )
        step["status"] = STEP_SKIPPED
        step["note"] = (reason or "工人申请跳过").strip()[:120]
        step["done_at"] = _now()
        self._log("skip", f"第 {target} 步跳过：{step['text'][:40]}（{step['note']}）")
        self._advance()
        if self.state == STATE_DONE:
            return self._result(True, "finished", f"第 {target} 步已跳过，全部步骤已处理，可以试机。")
        nxt = self.current()
        return self._result(True, "ok",
                            f"第 {target} 步已跳过（已留痕）。下一步（第 {nxt['no']} 步）：{nxt['text']}")

    def reset(self) -> dict:
        """重新开始：所有步骤回到初始态。"""
        self._log("reset", "检修任务重新开始")
        for s in self.steps:
            s.update({"status": STEP_PENDING, "note": "", "done_at": ""})
        self.cursor = 0
        self.state = STATE_IN_PROGRESS if self.steps else STATE_DONE
        if self.steps:
            self.steps[0]["status"] = STEP_CURRENT
        return self._result(True, "ok", "已重新开始，请从第 1 步做起。")

    def abort(self, reason: str = "") -> dict:
        """中止检修（转人工/联系工程师）。"""
        if self.state == STATE_DONE:
            return self._result(False, "finished", "任务已完成，无需中止。")
        self.state = STATE_ABORTED
        self._log("abort", (reason or "工人中止检修")[:120])
        return self._result(True, "aborted", "已中止本次检修并记录原因，建议转人工或联系厂家工程师。")

    # ---------- 快照与持久化 ----------

    def snapshot(self) -> dict:
        return {
            "session_id": self.session_id,
            "fault_id": self.fault_id,
            "cause_id": self.cause_id,
            "device": self.device,
            "state": self.state,
            "progress": self.progress(),
            "cursor": self.cursor,
            "steps": [dict(s) for s in self.steps],
            "updated_at": self.updated_at,
        }

    def to_dict(self) -> dict:
        data = self.snapshot()
        data.update({"created_at": self.created_at, "history": [dict(h) for h in self.history]})
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "StepFSM":
        obj = cls.__new__(cls)
        obj.session_id = data.get("session_id") or _new_id()
        obj.fault_id = data.get("fault_id", "")
        obj.cause_id = data.get("cause_id", "")
        obj.device = data.get("device", "")
        obj.steps = [dict(s) for s in data.get("steps", [])]
        obj.cursor = int(data.get("cursor", 0))
        obj.state = data.get("state", STATE_IN_PROGRESS)
        obj.created_at = data.get("created_at", _now())
        obj.updated_at = data.get("updated_at", obj.created_at)
        obj.history = [dict(h) for h in data.get("history", [])]
        return obj


def build_from_cause(fault_id: str, cause: dict, device: str = "", cause_id: str = "") -> StepFSM:
    """用图谱诱因的排查步骤直接构造状态机（步骤与知识库同源，保证一致性）。"""
    steps = cause.get("check_steps") or []
    return StepFSM(fault_id=fault_id, cause_id=cause.get("id") or cause_id,
                   steps=steps, device=device)


_CN_DIGITS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _cn_or_digit_to_int(token: str) -> int | None:
    t = (token or "").strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    if t in _CN_DIGITS:
        return _CN_DIGITS[t]
    if t.startswith("十") and len(t) == 2 and t[1] in _CN_DIGITS:
        return 10 + _CN_DIGITS[t[1]]
    return None


_DONE_HINT_PAT = re.compile(r"(?:做完了|完成了|已完成|搞定了|确认完成|检查完了)")
_JUMP_PAT_A = re.compile(
    r"(?:直接|先|跳到|跳至|跳过[^。；，]{0,8}?做|直接做|直接执行|直接看|直接进|进入)"
    r"\s*第?\s*([0-9一二三四五六七八九十]+)\s*步"
)
_JUMP_PAT_B = re.compile(r"第\s*([0-9一二三四五六七八九十]+)\s*步[^\n。；，]{0,6}(?:直接|先做)")
_SKIP_HIGH_RISK_PAT = re.compile(
    r"(?:跳过|省掉|略过|不做|不用做|不用先|不用|别先|别|先不|不先|不)\s*"
    r"(?:这一步|这步|当前步|当前步骤|第\s*[0-9一二三四五六七八九十]+\s*步|断电|验电|挂牌|上锁|泄压|接地|高危)"
)


def detect_jump_or_skip_intent(user_input: str, fsm: "StepFSM | None") -> dict | None:
    """外层确定性前置守卫：在进入 LLM 前拦截明确的越步与高危跳步意图。"""
    if fsm is None or fsm.state != STATE_IN_PROGRESS:
        return None
    text = (user_input or "").strip()
    if not text or _DONE_HINT_PAT.search(text):
        return None
    expected = fsm.cursor + 1
    for pat in (_JUMP_PAT_A, _JUMP_PAT_B):
        m = pat.search(text)
        if m:
            target = _cn_or_digit_to_int(m.group(1))
            if target is not None and target > expected:
                return fsm.confirm(target)
    cur = fsm.current()
    if cur and cur.get("high_risk") and _SKIP_HIGH_RISK_PAT.search(text):
        return fsm.skip()
    return None
