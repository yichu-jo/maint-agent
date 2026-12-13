# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kg.graph import FaultTree


class FaultMatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = FaultTree()

    def test_exact_alarm_code_matches(self):
        cases = {
            "VMC850 开机报伺服过载 X03 主轴转不动": "F_SERVO_OVERLOAD",
            "报警码 431，怎么处理": "F_SERVO_OVERLOAD",
            "报 506 报警": "F_LUB_PRESSURE",
            "主轴 751 过热": "F_SPINDLE_OVERHEAT",
        }
        for text, fid in cases.items():
            with self.subTest(text=text):
                fault = self.kg.match_fault(text)
                self.assertIsNotNone(fault, text)
                self.assertEqual(fault["id"], fid)

    def test_lowercase_code_matches(self):
        fault = self.kg.match_fault("报 x03 报警")
        self.assertEqual(fault["id"], "F_SERVO_OVERLOAD")

    def test_code_embedded_in_longer_token_does_not_match(self):
        for text in ("转速 24312 正常", "A751B 模块报警", "4312 号油"):
            with self.subTest(text=text):
                self.assertIsNone(self.kg.match_fault(text), text)

    def test_slash_separated_codes_match(self):
        fault = self.kg.match_fault("报警码 431/X03")
        self.assertEqual(fault["id"], "F_SERVO_OVERLOAD")

    def test_code_adjacent_to_chinese_still_matches(self):
        fault = self.kg.match_fault("报X03警")
        self.assertEqual(fault["id"], "F_SERVO_OVERLOAD")

    def test_chinese_keyword_still_matches(self):
        fault = self.kg.match_fault("加工出来工件尺寸漂移了")
        self.assertEqual(fault["id"], "F_SIZE_DRIFT")

    def test_no_match_returns_none(self):
        self.assertIsNone(self.kg.match_fault("打印机卡纸"))

    def test_ck6140_lathe_faults_and_attribution(self):
        for fid in ("F_TURRET_INDEX", "F_CHUCK_CLAMP", "F_TAILSTOCK_QUILL", "F_THREAD_PITCH"):
            self.assertEqual(self.kg.faults[fid]["device"], "CK6140")
        hit1 = self.kg.match_fault("CK6140 数控车床尾座顶紧压力不足，顶尖松动抖动")
        self.assertIsNotNone(hit1)
        self.assertEqual(hit1["id"], "F_TAILSTOCK_QUILL")
        hit2 = self.kg.match_fault("CK6140 车削螺纹乱扣，螺距不稳定")
        self.assertIsNotNone(hit2)
        self.assertEqual(hit2["id"], "F_THREAD_PITCH")


if __name__ == "__main__":
    unittest.main(verbosity=2)
