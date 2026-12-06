# -*- coding: utf-8 -*-
"""Modbus TCP 协议层测试：报文回路 / 定点缩放 / 传感链路集成 / 故障兜底。"""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import plc_link as plc
import sensors


class PlcLinkTests(unittest.TestCase):
    """协议层本机回路：服务端写寄存器 → 客户端标准 Modbus TCP 读回。"""

    @classmethod
    def setUpClass(cls):
        cls.devices = {"TEST01": ["temp", "pressure"]}
        cls.metrics = {
            "temp": {"label": "温度", "unit": "°C"},
            "pressure": {"label": "压力", "unit": "bar"},
        }
        plc.setup(cls.devices, cls.metrics)
        plc._disabled = False
        plc._started = False
        plc.ensure_started()
        time.sleep(0.5)

    def test_loopback_roundtrip(self):
        raw = {("TEST01", "temp"): 42.7, ("TEST01", "pressure"): 5.2}
        plc.push_values(raw)
        back = plc.read_all()
        self.assertIsNotNone(back)
        self.assertAlmostEqual(back[("TEST01", "temp")], 42.7, places=1)
        self.assertAlmostEqual(back[("TEST01", "pressure")], 5.2, places=1)

    def test_fixed_point_scaling(self):
        plc.push_values({("TEST01", "temp"): 65.0})
        back = plc.read_all()
        self.assertEqual(back[("TEST01", "temp")], 65.0)

    def test_external_master_writes_register(self):
        """外部主站兼容性：客户端写单寄存器(0x06)，服务端存储生效并被读回。"""
        cli = plc._Client(plc.SERVER_HOST, plc.SERVER_PORT)
        self.assertTrue(cli._connect())
        import struct
        pdu = struct.pack(">BHH", 6, plc._addr_of[("TEST01", "pressure")], 48)
        resp = cli._transact(pdu)
        self.assertIsNotNone(resp)
        cli._close()
        back = plc.read_all()
        self.assertEqual(back[("TEST01", "pressure")], 4.8)

    def test_status_fields(self):
        st = plc.status()
        self.assertEqual(st["mode"], "modbus-loopback")
        self.assertIn("registers", st)

    @classmethod
    def tearDownClass(cls):
        plc.reset_for_test()


class SensorPlcIntegrationTests(unittest.TestCase):
    """传感链路集成：读数经协议回路后与写入值一致，事件引擎照常工作。"""

    def setUp(self):
        sensors.reset_for_test()
        plc.setup(sensors.DEVICES, sensors.METRICS)
        plc._disabled = False
        plc._started = False
        plc.ensure_started()
        time.sleep(0.5)

    def test_readings_pass_through_protocol(self):
        # 两次越限 → 告警事件；读数应与注入值一致（经 Modbus 回路无损返回）
        self._ticks(2, {("VMC850", "chuck_pressure"): 3.0})
        evs = [e for e in sensors.events() if e["metric"] == "chuck_pressure"]
        self.assertEqual(len(evs), 1)
        rd = sensors.readings()["VMC850"]["chuck_pressure"]
        self.assertEqual(rd["v"], 3.0)
        self.assertFalse(rd["ok"])

    def test_mode_reports_loopback(self):
        self._ticks(1)
        st = plc.status()
        self.assertEqual(st["mode"], "modbus-loopback")

    def _ticks(self, n, overrides=None):
        for _ in range(n):
            sensors._tick(overrides)

    def tearDown(self):
        plc.reset_for_test()
        sensors.reset_for_test()


if __name__ == "__main__":
    unittest.main(verbosity=2)
