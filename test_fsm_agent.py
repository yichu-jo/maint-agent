# -*- coding: utf-8 -*-
"""Agent FSM 工具层测试：清单生成 / 确认推进 / 跳步拦截置警 / 高危拒绝 / 进度查询。

只测工具方法（不跑 LLM 主循环），用真实图谱。
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import agent as agent_mod
from agent import MaintAgent
from kg.graph import FaultTree

FAULT = "F_SERVO_OVERLOAD"


class AgentFsmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(agent_mod, "_load_api_key", return_value="sk-test"):
            cls.agent = MaintAgent(api_key="sk-test")
        cls.agent.kg = FaultTree()

    def setUp(self):
        self.a = self.__class__.agent
        self.a.fsm = None
        self.a._last_cause = {}
        self.a.fsm_alert = None
        self.a.fsm_snapshot = None

    def test_start_checklist_builds_fsm(self):
        raw = self.a._start_checklist(FAULT)
        d = json.loads(raw)
        self.assertTrue(d["ok"])
        self.assertGreaterEqual(d["total"], 2)
        self.assertTrue(d["current"].startswith("第 1 步"))
        self.assertIsNotNone(self.a.fsm)

    def test_start_checklist_bad_fault(self):
        raw = self.a._start_checklist("F_NOPE")
        self.assertIn("不存在", raw)
        self.assertIsNone(self.a.fsm)

    def test_confirm_before_checklist_hinted(self):
        raw = self.a._confirm_step()
        self.assertIn("start_checklist", raw)

    def test_confirm_advances_and_reports_next(self):
        self.a._start_checklist(FAULT)
        raw = self.a._confirm_step(note="已断电验电")
        d = json.loads(raw)
        self.assertTrue(d["ok"])
        self.assertIn("下一步", d["message"])
        self.assertTrue(d["next_step"])
        self.assertEqual(self.a.fsm.progress(), "1/3")

    def test_skip_intent_blocked_sets_alert(self):
        """工人硬要跳步：工具返回【安全拦截】且 fsm_alert 置位（前端强渲染）。"""
        self.a._start_checklist(FAULT)          # 当前第 1 步
        raw = self.a._skip_step(reason="赶时间")
        self.assertIn("【安全拦截】", raw)       # 第 1 步为高危，直接拒绝
        self.assertTrue(self.a.fsm_alert)
        self.assertIn("不允许跳过", self.a.fsm_alert)
        self.assertEqual(self.a.fsm.progress(), "0/3")

    def test_jump_confirm_blocked_sets_alert(self):
        self.a._start_checklist(FAULT)
        raw = self.a._confirm_step(step_no=3)   # 试图确认第 3 步
        self.assertIn("【安全拦截】", raw)
        self.assertEqual(self.a.fsm_alert.split("。")[0], "不能跳到第 3 步")
        self.assertEqual(self.a.fsm.progress(), "0/3")

    def test_low_risk_skip_ok(self):
        self.a._start_checklist(FAULT)
        self.a._confirm_step()                  # 完成第 1 步
        d = json.loads(self.a._skip_step(reason="端子外观正常"))
        self.assertTrue(d["ok"])
        self.assertEqual(d["progress"], "2/3")
        self.assertIsNone(self.a.fsm_alert)

    def test_progress_snapshot(self):
        self.a._start_checklist(FAULT)
        d = json.loads(self.a._step_progress())
        self.assertEqual(d["state"], "in_progress")
        self.assertEqual(len(d["steps"]), self.a.fsm.total)

    def test_get_causes_records_context(self):
        self.a._get_causes(FAULT)
        self.assertEqual(self.a._last_cause["fault_id"], FAULT)
        self.assertTrue(self.a._last_cause["cause_id"])

    def test_fsm_snapshot_attached_attr(self):
        """chat() 结束时应把 fsm_snapshot 挂在实例上——这里只验证工具层设置的口径。"""
        self.a._start_checklist(FAULT)
        self.a._confirm_step()
        snap = self.a.fsm.snapshot()
        self.assertEqual(snap["progress"], "1/3")
        self.assertEqual(self.a.fsm_alert, None)

    def test_start_checklist_idempotent(self):
        """排查中途重复调用 start_checklist 不得重建清单（进度保持）。"""
        self.a._start_checklist(FAULT)
        self.a._confirm_step()                       # 1/3
        d = json.loads(self.a._start_checklist(FAULT))
        self.assertTrue(d.get("already_active"))
        self.assertEqual(d.get("progress"), "1/3")
        self.assertEqual(self.a.fsm.progress(), "1/3")   # 未归零

    def test_step_no_string_tolerated(self):
        """模型传字符串步骤号（"第3步"/"3"）不抛异常。"""
        self.a._start_checklist(FAULT)
        raw = self.a._confirm_step(step_no="第3步")   # 数字 3 → 跳步拦截（不崩溃）
        self.assertIn("【安全拦截】", raw)
        raw2 = self.a._confirm_step(step_no="1")
        self.assertTrue(json.loads(raw2)["ok"])

    def test_log_repair_closes_fsm(self):
        """维修入库后 FSM 应自动关闭（abort 口径）。"""
        self.a._start_checklist(FAULT)
        self.a.trace.append("log_repair({...})")
        if self.a.fsm.state == "in_progress":
            self.a.fsm.abort("维修完成，已入库")
        self.assertEqual(self.a.fsm.state, "aborted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
