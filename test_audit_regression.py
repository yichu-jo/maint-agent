# -*- coding: utf-8 -*-
"""全面巡检回归：FSM 记录设备型号 / 图谱保存接口容错 / 末标签清除 / 升级备件同步 / 图谱完整性。"""
import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import auth as auth_hub
import kg.graph as kg_graph
import log_adapter
import store
import webapp
from agent import MaintAgent
from kg.graph import FaultTree


class AuditRegressionTests(unittest.TestCase):
    def test_split_codes_accepts_list_and_str(self):
        self.assertEqual(webapp._split_codes(["尾座", "顶尖"]), ["尾座", "顶尖"])
        self.assertEqual(webapp._split_codes("尾座, 顶尖/乱扣"), ["尾座", "顶尖", "乱扣"])
        self.assertEqual(webapp._split_codes(None), [])

    def test_fsm_records_device_from_graph(self):
        a = MaintAgent.__new__(MaintAgent)
        a.kg = FaultTree()
        a.fsm = None
        a._cite = lambda *_a, **_k: None
        a._start_checklist("F_THREAD_PITCH", "C_THREAD_BELT")
        self.assertEqual(a.fsm.snapshot()["device"], "CK6140")

    def test_graph_referential_integrity(self):
        kg = FaultTree()
        meta_devs = set(kg.data["meta"]["devices"])
        for fid, f in kg.faults.items():
            self.assertIn(f["device"], meta_devs, fid)
            for cid in f["causes"]:
                self.assertIn(cid, kg.causes, f"{fid}->{cid}")
        for cid, c in kg.causes.items():
            self.assertTrue(c["check_steps"], cid)
            for pid in c.get("parts", []):
                self.assertIn(pid, kg.parts, f"{cid}->{pid}")

    def test_kg_save_clear_last_tag_register_new_device_and_list_steps(self):
        """验证：① 删空最后一个标签真正清零；② 新增机型自动写入 meta.devices；③ 诱因步骤兼容列表传参。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_kg = tmp / "fault_tree.json"
            shutil.copy2(kg_graph.KG_PATH, tmp_kg)
            orig_kg = webapp._KG
            orig_ret = webapp._RETRIEVER
            orig_kg_path = kg_graph.KG_PATH
            orig_store = store.swap_db_for_test(tmp / "maint.db")
            orig_auth = auth_hub.swap_db_for_test(tmp / "users.db")
            kg_graph.KG_PATH = tmp_kg
            webapp._KG = None
            webapp._RETRIEVER = None
            try:
                auth_hub.ensure_seed()
                c = webapp.app.test_client()
                with c.session_transaction() as sess:
                    sess["auth"] = True
                    sess["sid"] = "audit-admin"
                    sess["user"] = {"username": "admin", "role": "admin", "display_name": "管理员"}
                with patch.object(webapp, "STATE_DIR", tmp):
                    r = c.post("/api/kg/fault/save", json={
                        "name": "丝杠热伸长",
                        "device": "HMC630",
                        "alarm_codes": ["热伸长"],
                        "tags": ["主轴", "精度"],
                    })
                    self.assertEqual(r.status_code, 200)
                    fid = r.get_json()["id"]
                    kg_now = webapp._shared_knowledge()[0]
                    self.assertIn("HMC630", kg_now.data["meta"]["devices"])
                    self.assertEqual(kg_now.faults[fid]["tags"], ["主轴", "精度"])

                    # 删空最后一个标签
                    r2 = c.post("/api/kg/fault/save", json={
                        "id": fid, "name": "丝杠热伸长", "device": "HMC630", "tags": "",
                    })
                    self.assertEqual(r2.status_code, 200)
                    self.assertNotIn("tags", webapp._shared_knowledge()[0].faults[fid])

                    # check_steps 传列表不报 500
                    r3 = c.post("/api/kg/cause/save", json={
                        "fault_id": fid,
                        "name": "冷机预热不足",
                        "check_steps": ["主轴低速空转 15 分钟", "复检首件尺寸"],
                    })
                    self.assertEqual(r3.status_code, 200)
                    cid = r3.get_json()["id"]
                    self.assertEqual(len(webapp._shared_knowledge()[0].causes[cid]["check_steps"]), 2)
            finally:
                store.restore_db_for_test(orig_store)
                auth_hub.restore_db_for_test(orig_auth)
                kg_graph.KG_PATH = orig_kg_path
                webapp._KG = orig_kg
                webapp._RETRIEVER = orig_ret

    def test_upgraded_db_syncs_new_seed_parts_without_reset(self):
        """已迁移过的旧版 SQLite 升级时，也能自动补齐新机型备件（SP-011/SP-012）。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "maint.db"
            # 先在独立连接里构造只有旧标记 legacy_parts 且仅含 1 条备件的存量库，再切换 store
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO meta VALUES('legacy_parts', 'done')")
            conn.execute("CREATE TABLE parts (pid TEXT PRIMARY KEY, data TEXT NOT NULL)")
            conn.execute("INSERT INTO parts VALUES('SP-001', ?)",
                         (json.dumps({"id": "SP-001", "name": "伺服驱动器", "stock": 9}),))
            conn.commit()
            conn.close()

            orig_store = store.swap_db_for_test(db_path)
            try:
                parts = {p["id"]: p for p in store.list_parts()}
                self.assertIn("SP-011", parts)
                self.assertIn("SP-012", parts)
                # 不覆盖存量记录的自有库存数值
                self.assertEqual(parts["SP-001"]["stock"], 9)
            finally:
                store.restore_db_for_test(orig_store)

    def test_log_adapter_handles_unstocked_part_safely(self):
        """图谱配件在库存未录入时，log_adapter 不得越界崩溃，且工单写入沙箱库不污染真实数据。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_store = store.swap_db_for_test(Path(tmpdir) / "maint.db")
            try:
                kg = FaultTree()
                msg = log_adapter.parse_and_alert("2026-12-13 10:00:00 ALARM 500 超程", kg)
                self.assertIsNotNone(msg)
                self.assertIn("工单", msg)
            finally:
                store.restore_db_for_test(orig_store)

    def test_next_seq_id_avoids_overwrite_after_deletion(self):
        """中间节点/工单被删除后，新生成流水号不得覆写尾号已有节点。"""
        from kg.graph import next_seq_id
        self.assertEqual(next_seq_id("MT-", ["MT-001", "MT-003"]), "MT-004")
        self.assertEqual(next_seq_id("WO-20261214-", []), "WO-20261214-001")
        self.assertEqual(next_seq_id("C_REFLOW_", ["C_REFLOW_002", "C_REFLOW_011"]), "C_REFLOW_012")

    def test_missing_api_key_returns_json_error_and_bad_import_returns_400(self):
        """无 DEEPSEEK_API_KEY 时对话接口返回 JSON 错误而非 500 HTML；坏文件导入返回 400；保养周期下限为 1 天。"""
        import io
        import os
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_store = store.swap_db_for_test(tmp / "maint.db")
            orig_auth = auth_hub.swap_db_for_test(tmp / "users.db")
            webapp._AGENTS.clear()
            webapp._RATE_LIMITER.reset()
            try:
                c = webapp.app.test_client()
                with c.session_transaction() as sess:
                    sess["auth"] = True
                    sess["sid"] = "no-key-test"
                    sess["user"] = {"username": "admin", "role": "admin", "display_name": "管理员"}
                with patch.object(webapp, "STATE_DIR", tmp), \
                     patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False), \
                     patch("agent._load_api_key", return_value=None):
                    r_stream = c.post("/api/chat/stream", json={"message": "431 报警"})
                    self.assertEqual(r_stream.status_code, 500)
                    self.assertIn("DeepSeek API Key", (r_stream.get_json() or {}).get("error", ""))

                    r_chat = c.post("/api/chat", json={"message": "431 报警"})
                    self.assertEqual(r_chat.status_code, 500)
                    self.assertIn("DeepSeek API Key", (r_chat.get_json() or {}).get("error", ""))

                    bad_import = c.post("/api/kg/import", data={"file": (io.BytesIO(b"not-a-zip"), "bad.xlsx")})
                    self.assertEqual(bad_import.status_code, 400)
                    self.assertIn("格式", bad_import.get_json().get("error", ""))

                    r_task = c.post("/api/maint/tasks", json={"name": "零周期防护测试", "cycle_days": 0})
                    self.assertEqual(r_task.status_code, 200)
                    self.assertEqual(r_task.get_json()["task"]["cycle_days"], 1)

                    r_neg = c.post("/api/maint/tasks", json={"name": "负周期防护测试", "cycle_days": -5})
                    self.assertEqual(r_neg.status_code, 200)
                    self.assertEqual(r_neg.get_json()["task"]["cycle_days"], 1)

                    r_bad_date = c.post("/api/maint/tasks", json={"name": "坏日期", "last_done": "not-a-date"})
                    self.assertEqual(r_bad_date.status_code, 400)
            finally:
                webapp._AGENTS.clear()
                webapp._RATE_LIMITER.reset()
                store.restore_db_for_test(orig_store)
                auth_hub.restore_db_for_test(orig_auth)

    def test_plc_read_failure_updates_last_error_and_dockerignore_exists(self):
        """Modbus 读取失败应正确更新 status().last_error；容器打包须屏蔽敏感文件。"""
        import plc_link as plc
        orig_state = (plc._disabled, plc._addr_of, plc._n_regs, plc._failures, plc._mode, plc._last_error, plc.EXTERNAL_HOST, plc.EXTERNAL_PORT)
        try:
            plc._disabled = False
            plc._addr_of = {("VMC850", "chuck_pressure"): 0}
            plc._n_regs = 1
            plc._failures = 0
            plc._mode = "modbus-external"
            plc._last_error = ""
            plc.EXTERNAL_HOST = "127.0.0.1"
            plc.EXTERNAL_PORT = 1
            self.assertIsNone(plc.read_all())
            self.assertIn("读取失败", plc.status()["last_error"])
        finally:
            (plc._disabled, plc._addr_of, plc._n_regs, plc._failures, plc._mode, plc._last_error, plc.EXTERNAL_HOST, plc.EXTERNAL_PORT) = orig_state

        di = (Path(__file__).parent / ".dockerignore").read_text(encoding="utf-8")
        for pat in (".env", ".git/", "data/.secret_key", "data/*.db"):
            self.assertIn(pat, di)

    def test_all_html_dom_ids_handlers_and_kg_step_hygiene(self):
        """所有页面引用的 DOM ID 与内联事件函数必须真实存在（防导出 PDF 等按钮空指针）；图谱无测试残余。"""
        import re
        static_dir = Path(__file__).parent / "static"
        for page in sorted(static_dir.glob("*.html")):
            html = page.read_text(encoding="utf-8")
            defined_ids = set(re.findall(r"""\bid\s*=\s*["']([^"'$]+)["']""", html))
            defined_ids |= set(re.findall(r"""\.id\s*=\s*["']([^"']+)["']""", html))
            used_ids = set(re.findall(r"""(?:\$|getElementById)\(\s*["']([^"']+)["']\s*\)""", html))
            used_q_ids = set(re.findall(r"""querySelector(?:All)?\(\s*["']#([A-Za-z0-9_-]+)""", html))
            self.assertEqual((used_ids | used_q_ids) - defined_ids, set(), f"{page.name} 存在缺失的 DOM ID")

            called_fns = set(re.findall(r"""\bon(?:click|change|submit|input|keydown)\s*=\s*["']\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(""", html))
            defined_fns = set(re.findall(r"""\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(""", html))
            defined_fns |= set(re.findall(r"""\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=""", html))
            self.assertEqual(called_fns - defined_fns - {"alert", "confirm", "prompt", "$"}, set(), f"{page.name} 存在未定义事件函数")

        kg = FaultTree()
        raw_kg = (Path(__file__).parent / "kg" / "fault_tree.json").read_text(encoding="utf-8")
        self.assertNotIn("R-TEST-", raw_kg)
        for cid, c in kg.causes.items():
            self.assertGreaterEqual(len(c["check_steps"]), 2, f"{cid} 步骤不足 2 步")


if __name__ == "__main__":
    unittest.main(verbosity=2)
