# -*- coding: utf-8 -*-
"""案例解析层与入库标签测试：文本解析 / 报警码纠偏 / 规则标签 / 合并打标 / 高频复发。

图谱仅内存使用，不落盘。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import case_parse
from case_parse import maybe_correct_fault, parse_case, rule_tags, split_sentences
from kg.graph import FaultTree
from kg_review import _tags_for_merge

FAULT = "F_SERVO_OVERLOAD"


class SplitTests(unittest.TestCase):
    def test_split_sentences(self):
        self.assertEqual(split_sentences("查了线缆。更换编码器线缆；\n试机正常"),
                         ["查了线缆", "更换编码器线缆", "试机正常"])
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences(None), [])


class ParseCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = FaultTree()

    def test_full_case(self):
        rec = {
            "device": "VMC850",
            "fault": "报警 X03 伺服过载，主轴转不动",
            "root_cause": "编码器线缆破损短路",
            "action": "更换编码器线缆，试机正常",
        }
        p = parse_case(rec, self.kg)
        self.assertEqual(p["device"], "VMC850")
        self.assertIn("X03", p["alarm_codes"])
        self.assertEqual(p["fault_guess"]["id"], FAULT)          # 报警码强匹配
        self.assertTrue(p["recovered"])
        self.assertTrue(any("更换" in a for a in p["actions"]))
        self.assertIn("伺服过载", p["case_text"])

    def test_device_extracted_from_fault_text(self):
        rec = {"device": "", "fault": "VMC-650 润滑压力低", "root_cause": "", "action": ""}
        self.assertEqual(parse_case(rec, self.kg)["device"], "VMC650")

    def test_code_hits_maps_to_graph(self):
        rec = {"device": "VMC850", "fault": "报 431 报警", "root_cause": "", "action": ""}
        p = parse_case(rec, self.kg)
        self.assertEqual(p["code_hits"][0]["fault_id"], FAULT)

    def test_substring_code_not_false_positive(self):
        rec = {"device": "VMC850", "fault": "加工编号 4312 的工件时异响", "root_cause": "", "action": ""}
        p = parse_case(rec, self.kg)
        self.assertNotIn("431", p["alarm_codes"])                # 边界保护：4312 不拆出 431

    def test_device_number_not_alarm_code(self):
        """设备型号 VMC850 与单据号里的数字段不得混入报警码。"""
        rec = {"device": "VMC850", "fault": "润滑压力低", "root_cause": "",
               "action": "已处理，工单 WO-20261127-006 已同步，试机正常"}
        p = parse_case(rec, self.kg)
        self.assertEqual(p["alarm_codes"], [])                   # 无真实报警码
        self.assertFalse(any("850" in c or c.endswith("006") for c in p["alarm_codes"]))

    def test_part_hit(self):
        names = [p["name"] for p in self.kg.parts.values()]
        self.assertTrue(names, "图谱需有备件数据")
        kw = names[0][:4]
        rec = {"device": "VMC850", "fault": "异响", "root_cause": "", "action": f"更换{names[0]}后试机正常"}
        p = parse_case(rec, self.kg)
        self.assertTrue(p["part_hits"], f"应命中备件 {kw}")

    def test_no_alarm_no_guess(self):
        rec = {"device": "VMC850", "fault": "声音不太对劲", "root_cause": "", "action": "紧固地脚螺栓"}
        p = parse_case(rec, self.kg)
        self.assertIsNone(p["fault_guess"])                      # 弱描述不强行匹配
        self.assertFalse(p["recovered"])

    def test_ck6140_extraction_and_no_6140_alarm_code(self):
        """数控车床 CK6140（含连字符写法）应被规范化识别，且 6140 不混入报警码。"""
        rec = {
            "device": "",
            "fault": "CK-6140 挑丝车削螺纹出现乱扣，多刀轨迹不重合",
            "root_cause": "主轴编码器同步带沾油打滑",
            "action": "擦净皮带轮并更换同步带，试机正常",
        }
        p = parse_case(rec, self.kg)
        self.assertEqual(p["device"], "CK6140")
        self.assertEqual(p["alarm_codes"], [])
        self.assertIsNotNone(p["fault_guess"])
        self.assertEqual(p["fault_guess"]["id"], "F_THREAD_PITCH")
        self.assertTrue(p["recovered"])

    def test_dynamic_custom_device_zero_code(self):
        """仅在 meta.devices 配置新机型（如线切割 DK7740），无需改代码即可动态抽取并过滤编号。"""
        import copy
        custom_kg = copy.deepcopy(self.kg)
        custom_kg.data["meta"]["devices"] = ["VMC850", "DK7740"]
        rec = {"device": "", "fault": "DK-7740 报 431 伺服过载", "root_cause": "", "action": ""}
        p = parse_case(rec, custom_kg)
        self.assertEqual(p["device"], "DK7740")
        self.assertEqual(p["alarm_codes"], ["431"])


class CorrectFaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = FaultTree()

    def _parsed(self, code="X03"):
        fid = self.kg.match_fault(f"报 {code}")["id"]
        return {"code_hits": [{"code": code, "fault_id": fid}], "fault_guess": {"id": fid, "name": ""}}

    def test_corrects_new_to_existing(self):
        draft = {"fault_id": "NEW", "fault_name": "主轴不转"}
        fid = maybe_correct_fault(draft, self._parsed())
        self.assertEqual(fid, FAULT)
        self.assertEqual(draft["fault_id"], FAULT)
        self.assertIn("纠偏", draft["corrected_by"])

    def test_no_correction_when_already_set(self):
        draft = {"fault_id": "F_LUB_PRESSURE"}
        self.assertIsNone(maybe_correct_fault(draft, self._parsed()))
        self.assertEqual(draft["fault_id"], "F_LUB_PRESSURE")

    def test_no_correction_without_evidence(self):
        draft = {"fault_id": "NEW"}
        self.assertIsNone(maybe_correct_fault(draft, {"code_hits": []}))


class TagTests(unittest.TestCase):
    def test_rule_tags(self):
        tags = rule_tags({"device": "VMC850", "alarm_codes": ["X03"], "code_hits": [{"code": "X03"}],
                          "recovered": True})
        self.assertEqual(tags, ["现场回流", "VMC850", "报警码X03", "已验证恢复"])

    def test_rule_tags_minimal(self):
        self.assertEqual(rule_tags({"device": "", "alarm_codes": [], "code_hits": [], "recovered": False}),
                         ["现场回流"])

    def test_merge_tags_basic(self):
        kg = FaultTree()
        cid = kg.add_cause("F_LUB_PRESSURE", name="测试诱因甲", check_steps=["看油位"], source="R-T1")
        tags = _tags_for_merge(kg, "F_LUB_PRESSURE", cid, {"tags": ["润滑"], "confidence": "高"},
                               {"device": "VMC850"}, auto=True)
        for t in ("润滑", "VMC850", "现场回流", "AI自动入库", "高置信"):
            self.assertIn(t, tags)
        self.assertEqual(kg.causes[cid]["tags"], tags)

    def test_high_frequency_fault_flag(self):
        """故障下已有 2 个以上回流诱因时，新诱因与故障节点都打"高频复发"。"""
        kg = FaultTree()
        cid = kg.add_cause("F_LUB_PRESSURE", name="测试诱因乙", check_steps=["查管路"], source="R-T2")
        tags = _tags_for_merge(kg, "F_LUB_PRESSURE", cid, {}, {"device": "VMC650"}, auto=False)
        self.assertIn("高频复发", tags)
        self.assertIn("高频复发", kg.faults["F_LUB_PRESSURE"].get("tags", []))

    def test_tags_dedup_and_cap(self):
        kg = FaultTree()
        cid = kg.add_cause("F_LUB_PRESSURE", name="测试诱因丙", check_steps=["s"], source="R-T3")
        draft = {"tags": ["润滑", "润滑", "机械"] + [f"t{i}" for i in range(12)], "confidence": "高"}
        tags = _tags_for_merge(kg, "F_LUB_PRESSURE", cid, draft, {"device": "VMC850"}, auto=False)
        self.assertEqual(len(tags), len(set(tags)))
        self.assertLessEqual(len(tags), 10)

    def test_unknown_cause_safe(self):
        kg = FaultTree()
        self.assertEqual(_tags_for_merge(kg, "F_LUB_PRESSURE", "C_NOPE", {}, {}, False), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
