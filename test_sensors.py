# -*- coding: utf-8 -*-
"""传感器仿真引擎测试：阈值告警 / 去重 / 恢复 / 演示注入 / 会话投递。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import sensors


class SensorSimTests(unittest.TestCase):
    def setUp(self):
        sensors.reset_for_test()

    def _ticks(self, n, overrides=None):
        for _ in range(n):
            sensors._tick(overrides)

    def test_breach_two_ticks_creates_event(self):
        self._ticks(2, {("VMC850", "chuck_pressure"): 3.0})
        evs = [e for e in sensors.events() if e["device"] == "VMC850" and e["metric"] == "chuck_pressure"]
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["status"], "active")
        self.assertEqual(evs[0]["metric_label"], "卡盘压力")
        self.assertIn("卡盘压力", evs[0]["question"])
        self.assertIn("偏低", evs[0]["question"])

    def test_one_tick_no_event(self):
        self._ticks(1, {("VMC850", "chuck_pressure"): 3.0})
        self.assertEqual(len(sensors.events()), 0)

    def test_no_duplicate_while_active(self):
        self._ticks(5, {("VMC850", "chuck_pressure"): 3.0})
        self.assertEqual(
            len([e for e in sensors.events()
                 if e["status"] == "active" and e["device"] == "VMC850" and e["metric"] == "chuck_pressure"]),
            1,
        )

    def test_recovery_resolves_event(self):
        self._ticks(2, {("VMC850", "chuck_pressure"): 3.0})
        self._ticks(3, {("VMC850", "chuck_pressure"): 5.2})  # 确定性恢复正常
        evs = [e for e in sensors.events() if e["device"] == "VMC850" and e["metric"] == "chuck_pressure"]
        self.assertEqual(evs[0]["status"], "resolved")

    def test_inject_triggers_alert(self):
        r = sensors.inject("VMC650", "lube_pressure")
        self.assertTrue(r["ok"])
        # 注入后异常工况持续 8~12 个采样，前 2 次必越限
        for _ in range(3):
            sensors._tick()
        evs = [e for e in sensors.events() if e["device"] == "VMC650" and e["metric"] == "lube_pressure"]
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["device"], "VMC650")
        self.assertIn("偏低", evs[0]["question"])

    def test_proactive_delivery_once_per_session(self):
        # 新访客语义：会话先打开（注册），之后才推送会话期间新触发的告警
        self.assertEqual(sensors.undelivered_for("session-abc-123"), [])  # 打开时不收旧告警
        self._ticks(2, {("VMC850", "chuck_pressure"): 3.0})  # 第 2 次越限 → 事件产生（active）
        first = sensors.undelivered_for("session-abc-123")
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["ask"], "VMC850 卡盘压力偏低，帮我排查原因")
        self.assertEqual(sensors.undelivered_for("session-abc-123"), [])  # 不重复推
        self.assertEqual(sensors.undelivered_for("session-xyz-456"), [])  # 会话开启后才触发的告警已推过给老会话；新会话不收历史告警

    def test_readings_structure(self):
        self._ticks(1)
        rd = sensors.readings()
        item = rd["VMC850"]["chuck_pressure"]
        for field in ("label", "v", "unit", "ok", "t"):
            self.assertIn(field, item)
        self.assertEqual(item["label"], "卡盘压力")
        self.assertEqual(item["unit"], "bar")

    def test_ck6140_dynamic_ask_prompt(self):
        self.assertEqual(sensors.undelivered_for("session-ck-001"), [])
        self._ticks(2, {("CK6140", "chuck_pressure"): 2.8, ("VMC850", "chuck_pressure"): 2.9})
        pushed = sensors.undelivered_for("session-ck-001")
        self.assertEqual(len(pushed), 2)
        self.assertEqual(len({e["id"] for e in pushed}), 2)
        ck = next(e for e in pushed if e["device"] == "CK6140")
        self.assertEqual(ck["ask"], "CK6140 卡盘压力偏低，帮我排查原因")


if __name__ == "__main__":
    unittest.main(verbosity=2)
