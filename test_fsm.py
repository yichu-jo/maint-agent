# -*- coding: utf-8 -*-
"""排查步骤状态机（FSM）测试：顺序推进 / 跳步拦截 / 高危不可跳过 / 幂等 / 中止 / 序列化。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fsm import (STATE_ABORTED, STATE_DONE, STATE_IN_PROGRESS, STEP_CURRENT,
                 STEP_DONE, STEP_PENDING, STEP_SKIPPED, StepFSM, build_from_cause,
                 infer_risk, is_high_risk)
from kg.graph import FaultTree

STEPS = [
    "断电并挂牌上锁，验电确认无电",
    "检查气源三联件压力表读数",
    "检查卡盘夹紧油缸是否漏油",
    "更换密封圈后试机",
]


class InitTests(unittest.TestCase):
    def test_first_step_is_current(self):
        f = StepFSM("F_X", "C_X", STEPS)
        self.assertEqual(f.state, STATE_IN_PROGRESS)
        self.assertEqual(f.steps[0]["status"], STEP_CURRENT)
        self.assertTrue(all(s["status"] == STEP_PENDING for s in f.steps[1:]))
        self.assertEqual(f.progress(), "0/4")
        self.assertEqual(f.current()["no"], 1)

    def test_step_no_is_sequential_after_blank_filtered(self):
        f = StepFSM(steps=["第一步", "  ", "第三步"])
        self.assertEqual([s["no"] for s in f.steps], [1, 2])
        self.assertEqual(f.total, 2)

    def test_empty_steps_is_done(self):
        f = StepFSM(steps=[])
        self.assertEqual(f.state, STATE_DONE)
        self.assertIsNone(f.current())

    def test_risk_auto_inferred(self):
        f = StepFSM(steps=STEPS)
        self.assertTrue(f.steps[0]["high_risk"])
        self.assertIn("断电", f.steps[0]["risk"])
        self.assertFalse(f.steps[1]["high_risk"])
        self.assertEqual(f.steps[1]["risk"], "")


class ConfirmTests(unittest.TestCase):
    def test_sequential_confirm(self):
        f = StepFSM(steps=STEPS)
        r = f.confirm()
        self.assertTrue(r["ok"])
        self.assertEqual(f.steps[0]["status"], STEP_DONE)
        self.assertEqual(f.current()["no"], 2)
        self.assertEqual(r["progress"], "1/4")
        self.assertIn("下一步", r["message"])

    def test_confirm_with_explicit_matching_no(self):
        f = StepFSM(steps=STEPS)
        self.assertTrue(f.confirm(1)["ok"])
        self.assertTrue(f.confirm(2)["ok"])
        self.assertEqual(f.progress(), "2/4")

    def test_skip_step_blocked(self):
        """核心：在只完成第 1 步时，试图确认第 3 步 → 判定跳步并拒绝。"""
        f = StepFSM(steps=STEPS)
        f.confirm()                       # 完成第 1 步，当前第 2 步
        r = f.confirm(3)
        self.assertFalse(r["ok"])
        self.assertEqual(r["kind"], "skip_blocked")
        self.assertIn("请先完成第 2 步", r["message"])
        self.assertEqual(f.current()["no"], 2)   # 状态未被推进
        self.assertEqual(f.steps[2]["status"], STEP_PENDING)

    def test_cannot_confirm_before_current(self):
        f = StepFSM(steps=STEPS)
        f.confirm()
        f.confirm()                       # 当前第 3 步
        r = f.confirm(1)                  # 回头确认已完成步骤 → 幂等成功但不倒退
        self.assertTrue(r["ok"])
        self.assertEqual(f.current()["no"], 3)
        self.assertEqual(f.progress(), "2/4")

    def test_finish_all(self):
        f = StepFSM(steps=STEPS)
        for _ in range(4):
            f.confirm()
        self.assertEqual(f.state, STATE_DONE)
        self.assertEqual(f.progress(), "4/4")
        r = f.confirm()
        self.assertFalse(r["ok"])
        self.assertEqual(r["kind"], "finished")

    def test_bad_index(self):
        f = StepFSM(steps=STEPS)
        r = f.confirm(9)
        self.assertFalse(r["ok"])
        self.assertEqual(r["kind"], "bad_index")

    def test_unparseable_step_no_treated_as_current(self):
        """步骤号传非数字字符串（模型幻觉入参）不崩溃，按当前步处理。"""
        f = StepFSM(steps=STEPS)
        r = f.confirm("第3步")          # 解析不出数字 → 视为当前步（第 1 步）
        self.assertTrue(r["ok"])
        self.assertEqual(f.progress(), "1/4")
        f2 = StepFSM(steps=["看压力表读数"])   # 无高危清单验证跳过容错
        r2 = f2.skip("随便")
        self.assertTrue(r2["ok"])

    def test_note_recorded(self):
        f = StepFSM(steps=STEPS)
        f.confirm(note="已断电，验电笔无显示")
        self.assertEqual(f.steps[0]["note"], "已断电，验电笔无显示")

    def test_high_risk_message_in_next_step(self):
        f = StepFSM(steps=["看压力表读数正常", "断电开盖检查接线"])
        r = f.confirm()
        self.assertIn("注意", r["message"])


class SkipTests(unittest.TestCase):
    def test_low_risk_skip_allowed(self):
        f = StepFSM(steps=["看压力表读数正常", "检查管路接头"])
        r = f.skip(reason="现场已确认无异常")
        self.assertTrue(r["ok"])
        self.assertEqual(f.steps[0]["status"], STEP_SKIPPED)
        self.assertEqual(f.current()["no"], 2)
        self.assertEqual(f.progress(), "1/2")

    def test_high_risk_skip_blocked(self):
        """核心：高危步骤不允许跳过。"""
        f = StepFSM(steps=STEPS)          # 第 1 步含断电验电
        r = f.skip(reason="赶时间")
        self.assertFalse(r["ok"])
        self.assertEqual(r["kind"], "high_risk_blocked")
        self.assertEqual(f.steps[0]["status"], STEP_CURRENT)
        self.assertEqual(f.cursor, 0)

    def test_skip_cross_step_blocked(self):
        f = StepFSM(steps=["看压力表", "查管路", "换滤芯"])
        f.skip()                          # 跳过第 1 步
        r = f.skip(3)                     # 试图跳过非当前步
        self.assertFalse(r["ok"])
        self.assertEqual(r["kind"], "skip_blocked")

    def test_skip_finishes_session(self):
        f = StepFSM(steps=["看压力表"])
        r = f.skip()
        self.assertTrue(r["ok"])
        self.assertEqual(f.state, STATE_DONE)


class ResetAbortTests(unittest.TestCase):
    def test_reset(self):
        f = StepFSM(steps=STEPS)
        f.confirm()
        f.confirm()
        f.reset()
        self.assertEqual(f.progress(), "0/4")
        self.assertEqual(f.current()["no"], 1)
        self.assertEqual(f.steps[1]["status"], STEP_PENDING)

    def test_abort_blocks_confirm(self):
        f = StepFSM(steps=STEPS)
        r = f.abort("工人发现漏电，转人工")
        self.assertTrue(r["ok"])
        self.assertEqual(f.state, STATE_ABORTED)
        r2 = f.confirm()
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["kind"], "aborted")

    def test_abort_when_done(self):
        f = StepFSM(steps=[])
        r = f.abort()
        self.assertFalse(r["ok"])

    def test_history_recorded(self):
        f = StepFSM(steps=STEPS)
        f.confirm()
        f.skip()          # 第 2 步低危，可跳过
        actions = [h["action"] for h in f.history]
        self.assertEqual(actions, ["confirm", "skip"])


class SerializeTests(unittest.TestCase):
    def test_roundtrip(self):
        f = StepFSM("F_X", "C_X", STEPS, device="VMC850")
        f.confirm()
        restored = StepFSM.from_dict(f.to_dict())
        self.assertEqual(restored.session_id, f.session_id)
        self.assertEqual(restored.progress(), "1/4")
        self.assertEqual(restored.current()["no"], 2)
        self.assertEqual(restored.history, f.history)
        self.assertTrue(restored.confirm()["ok"])   # 恢复后可继续推进

    def test_snapshot_shape(self):
        f = StepFSM(steps=STEPS)
        snap = f.snapshot()
        for key in ("session_id", "state", "progress", "cursor", "steps", "updated_at"):
            self.assertIn(key, snap)
        self.assertEqual(len(snap["steps"]), 4)


class HelperTests(unittest.TestCase):
    def test_is_high_risk(self):
        self.assertTrue(is_high_risk("先断电再开盖"))
        self.assertTrue(is_high_risk("修改参数 1815"))
        self.assertFalse(is_high_risk("看压力表读数"))

    def test_infer_risk_empty(self):
        self.assertEqual(infer_risk("看压力表读数"), "")
        self.assertIn("断电", infer_risk("断电后检查"))

    def test_build_from_cause(self):
        kg = FaultTree()
        fault = kg.faults["F_SERVO_OVERLOAD"]
        cid = fault["causes"][0]
        f = build_from_cause("F_SERVO_OVERLOAD", kg.causes[cid], device="VMC850", cause_id=cid)
        self.assertGreaterEqual(f.total, 2)
        self.assertEqual(f.cause_id, cid)
        self.assertEqual(f.device, "VMC850")
        self.assertEqual(f.steps[0]["text"], kg.causes[cid]["check_steps"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
