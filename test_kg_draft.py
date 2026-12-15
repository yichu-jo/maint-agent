# -*- coding: utf-8 -*-
"""AI 预审核草案单元测试：抽取归一化、队列流转、审核并入用草案字段。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import kg_review  # noqa: E402
import store  # noqa: E402
from kg_review import approve, build_draft, ensure_draft  # noqa: E402

REC = {
    "record_id": "R-TEST-001", "device": "VMC850",
    "fault": "报506润滑压力异常", "root_cause": "润滑管路接头渗油",
    "action": "紧固接头并补加46号导轨油，试机报警消除",
    "status": kg_review.STATUS_PENDING,
}


class _FakeCompletion:
    def __init__(self, content):
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]


def _fake_client(content):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _FakeCompletion(content))))


class BuildDraftTests(unittest.TestCase):
    def test_normalizes_model_output(self):
        raw = json.dumps({
            "fault_id": "F_LUB_PRESSURE", "alarm_codes": ["506", "506", ""],
            "cause_name": "润滑管路接头松动渗油", "check_steps": ["紧固接头", "补油", "", "试机"],
            "cost": "低", "risk": "低", "prob": "0.9", "tags": ["润滑", "渗油"],
            "confidence": "高",
        }, ensure_ascii=False)
        with patch.object(kg_review, "_client", return_value=_fake_client(raw)):
            d = build_draft(REC)
        self.assertEqual(d["fault_id"], "F_LUB_PRESSURE")
        self.assertEqual(d["alarm_codes"], ["506"])
        self.assertEqual(len(d["check_steps"]), 3)
        self.assertEqual(d["prob"], 0.8)   # 超出上限被钳到 0.8
        self.assertEqual(d["confidence"], "高")

    def test_invalid_fault_id_corrected_by_alarm_code(self):
        """LLM 给了不存在的 fault_id → 归一化为 NEW → 规则层按报警码 506 纠偏并入已有故障。"""
        raw = json.dumps({"fault_id": "F_NOT_EXIST", "cause_name": "X"}, ensure_ascii=False)
        with patch.object(kg_review, "_client", return_value=_fake_client(raw)):
            d = build_draft(REC)
        self.assertEqual(d["fault_id"], "F_LUB_PRESSURE")
        self.assertIn("纠偏", d.get("corrected_by", ""))

    def test_invalid_fault_id_falls_back_to_new(self):
        """无报警码证据时，无效 fault_id 退化为 NEW（不强行匹配）。"""
        rec = {"record_id": "R-TEST-002", "device": "VMC850",
               "fault": "声音不太对劲", "root_cause": "紧固件松动", "action": "紧固螺栓",
               "status": kg_review.STATUS_PENDING}
        raw = json.dumps({"fault_id": "F_NOT_EXIST", "cause_name": "X"}, ensure_ascii=False)
        with patch.object(kg_review, "_client", return_value=_fake_client(raw)):
            d = build_draft(rec)
        self.assertEqual(d["fault_id"], "NEW")
        self.assertTrue(d["fault_name"])

    def test_code_fence_stripped(self):
        raw = "```json\n" + json.dumps({"fault_id": "F_LUB_PRESSURE"}, ensure_ascii=False) + "\n```"
        with patch.object(kg_review, "_client", return_value=_fake_client(raw)):
            d = build_draft(REC)
        self.assertEqual(d["fault_id"], "F_LUB_PRESSURE")
        self.assertEqual(d["check_steps"], [REC["action"]])   # 模型没给步骤时回退处置动作


class QueueFlowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = store.swap_db_for_test(Path(self._tmp.name) / "test_draft.db")
        self.store = [dict(REC)]
        p = patch.object(kg_review, "_log_version", lambda *a, **k: None)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        store.restore_db_for_test(self._orig_db)
        self._tmp.cleanup()

    def _patch_queue(self):
        return (patch.object(kg_review, "_read_queue", side_effect=lambda: [dict(x) for x in self.store]),
                patch.object(kg_review, "_write_queue", side_effect=lambda items: setattr(self, "store", [dict(x) for x in items])))

    def test_ensure_draft_success(self):
        class _ConflictKG(FakeKG):
            def __init__(self):
                super().__init__()
                self.faults["F_LUB_PRESSURE"]["causes"] = ["C1", "C2"]
                self.causes["C2"] = {"name": "接头松动"}

        raw = json.dumps({"fault_id": "F_LUB_PRESSURE", "cause_name": "接头松动",
                          "check_steps": ["紧固"], "confidence": "高"}, ensure_ascii=False)
        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "_client", return_value=_fake_client(raw)), \
             patch.object(kg_review, "FaultTree", _ConflictKG):
            rec = ensure_draft("R-TEST-001")
        self.assertEqual(rec["draft_status"], "done")
        self.assertIn("draft", rec)
        self.assertEqual(rec["status"], kg_review.STATUS_PENDING)

    def test_ensure_draft_failure_degrades(self):
        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "_client", side_effect=RuntimeError("api down")):
            rec = ensure_draft("R-TEST-001")
        self.assertIn("草案生成失败", rec["status"])
        self.assertIn("draft_error", rec)

    def test_approve_uses_draft_fields(self):
        self.store[0]["draft"] = {
            "fault_id": "F_LUB_PRESSURE", "cause_name": "润滑管路接头松动",
            "check_steps": ["紧固接头", "补油试机"], "cost": "低", "risk": "低",
            "prob": 0.15, "tags": ["润滑"], "confidence": "高", "alarm_codes": ["506"],
        }
        captured = {}

        class _FakeKG:
            def __init__(self):
                self.faults = {"F_LUB_PRESSURE": {"name": "润滑系统压力异常", "causes": []}}
                self.causes = {"C_X": {"name": "润滑管路接头松动"}}
                self.data = {"meta": {"version": "1.6"}}

            def add_cause(self, fault_id, **kw):
                captured.update(kw, fault_id=fault_id)
                self.causes["C_X"] = {"name": kw.get("name", "")}
                return "C_X"

            def save(self):
                pass

            def observe_outcome(self, fault_id, cause_id, record_id=""):
                return True

            def ranking_delta(self, fault_id):
                return []

        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "FaultTree", _FakeKG):
            msg = approve("R-TEST-001")
        self.assertEqual(captured["fault_id"], "F_LUB_PRESSURE")
        self.assertEqual(captured["name"], "润滑管路接头松动")
        self.assertEqual(captured["cost"], "低")
        self.assertEqual(captured["prob"], 0.15)
        self.assertIn("置信度 高", msg)

    def test_approve_new_fault(self):
        self.store[0]["draft"] = {
            "fault_id": "NEW", "fault_name": "排屑器卡滞", "alarm_codes": ["900"],
            "cause_name": "铁屑缠积", "check_steps": ["断电清理"], "confidence": "中",
        }
        created = {}

        class _FakeKG:
            def __init__(self):
                self.faults = {"F_SERVO_OVERLOAD": {"causes": []}}
                self.causes = {"C_Y": {"name": "铁屑缠积"}}
                self.data = {"meta": {"version": "1.6"}}

            def add_fault(self, fid, **kw):
                created.update(id=fid, **kw)
                self.faults[fid] = {"causes": []}
                return fid

            def add_cause(self, fault_id, **kw):
                created["cause"] = fault_id
                return "C_Y"

            def save(self):
                pass

            def observe_outcome(self, fault_id, cause_id, record_id=""):
                return True

            def ranking_delta(self, fault_id):
                return []

        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "FaultTree", _FakeKG):
            msg = approve("R-TEST-001")
        self.assertEqual(created["id"], "F_REFLOW_001")
        self.assertEqual(created["name"], "排屑器卡滞")
        self.assertIn("F_REFLOW_001", msg)


class FakeKG:
    """轻量图谱替身：覆盖 ensure_draft 自动入库路径所需的 FaultTree 接口。"""

    def __init__(self):
        self.faults = {"F_LUB_PRESSURE": {"name": "润滑系统压力异常", "causes": ["C1"]}}
        self.causes = {"C1": {"name": "油品耗尽"}}
        self.data = {"meta": {"version": "1.7"}}

    def list_faults(self):
        return [{"id": k, "name": v["name"], "alarm_codes": []} for k, v in self.faults.items()]

    def add_cause(self, fault_id, **kw):
        self.added_cause = {"fault_id": fault_id, **kw}
        return "C_NEW"

    def add_fault(self, fid, **kw):
        self.faults[fid] = {"name": kw.get("name"), "causes": []}
        return fid

    def save(self):
        pass

    def observe_outcome(self, fault_id, cause_id, record_id=""):
        self.observed = {"fault_id": fault_id, "cause_id": cause_id, "record_id": record_id}
        return True

    def ranking_delta(self, fault_id):
        return []


class AutoMergeTests(unittest.TestCase):
    """高置信度自动入库 / 冲突转人工 / 中低置信转人工。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = store.swap_db_for_test(Path(self._tmp.name) / "test_automerge.db")
        self.store = [dict(REC)]
        p = patch.object(kg_review, "_log_version", lambda *a, **k: None)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        store.restore_db_for_test(self._orig_db)
        self._tmp.cleanup()

    def _patch_queue(self):
        return (patch.object(kg_review, "_read_queue", side_effect=lambda: [dict(x) for x in self.store]),
                patch.object(kg_review, "_write_queue", side_effect=lambda items: setattr(self, "store", [dict(x) for x in items])))

    def _draft_reply(self, confidence, cause="接头松动渗油"):
        return json.dumps({"fault_id": "F_LUB_PRESSURE", "cause_name": cause,
                           "check_steps": ["紧固接头"], "confidence": confidence}, ensure_ascii=False)

    def test_high_confidence_auto_merges(self):
        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "_client", return_value=_fake_client(self._draft_reply("高"))), \
             patch.object(kg_review, "FaultTree", FakeKG):
            rec = ensure_draft("R-TEST-001")
        self.assertEqual(rec["status"], kg_review.STATUS_MERGED)
        self.assertTrue(rec.get("auto_merged"))

    def test_high_confidence_with_conflict_stays_manual(self):
        pr, pw = self._patch_queue()
        # 诱因名与 FakeKG 中已有 C1「油品耗尽」同名（去空格比对）→ 冲突
        with pr, pw, patch.object(kg_review, "_client", return_value=_fake_client(self._draft_reply("高", cause="油品耗尽"))), \
             patch.object(kg_review, "FaultTree", FakeKG):
            rec = ensure_draft("R-TEST-001")
        self.assertEqual(rec["status"], kg_review.STATUS_PENDING)
        self.assertIn("疑似重复", rec.get("auto_note", ""))

    def test_medium_confidence_stays_manual(self):
        pr, pw = self._patch_queue()
        with pr, pw, patch.object(kg_review, "_client", return_value=_fake_client(self._draft_reply("中"))), \
             patch.object(kg_review, "FaultTree", FakeKG):
            rec = ensure_draft("R-TEST-001")
        self.assertEqual(rec["status"], kg_review.STATUS_PENDING)
        self.assertNotIn("auto_merged", rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
