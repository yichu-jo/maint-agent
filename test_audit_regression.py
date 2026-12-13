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
            orig_db, orig_sconn = store.DB_FILE, store._conn
            orig_udb, orig_uconn = auth_hub.USERS_DB, auth_hub._conn
            store._conn = None
            store.DB_FILE = tmp / "maint.db"
            auth_hub._conn = None
            auth_hub.USERS_DB = tmp / "users.db"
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
                if store._conn is not None:
                    store._conn.close()
                store._conn, store.DB_FILE = orig_sconn, orig_db
                if auth_hub._conn is not None:
                    auth_hub._conn.close()
                auth_hub._conn, auth_hub.USERS_DB = orig_uconn, orig_udb
                kg_graph.KG_PATH = orig_kg_path
                webapp._KG = orig_kg
                webapp._RETRIEVER = orig_ret

    def test_upgraded_db_syncs_new_seed_parts_without_reset(self):
        """已迁移过的旧版 SQLite 升级时，也能自动补齐新机型备件（SP-011/SP-012）。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "maint.db"
            orig_db, orig_conn = store.DB_FILE, store._conn
            store._conn = None
            store.DB_FILE = db_path
            try:
                # 构造只有旧标记 legacy_parts 且仅含 1 条备件的存量库
                conn = sqlite3.connect(db_path)
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT INTO meta VALUES('legacy_parts', 'done')")
                conn.execute("CREATE TABLE parts (pid TEXT PRIMARY KEY, data TEXT NOT NULL)")
                conn.execute("INSERT INTO parts VALUES('SP-001', ?)",
                             (json.dumps({"id": "SP-001", "name": "伺服驱动器", "stock": 9}),))
                conn.commit()
                conn.close()

                parts = {p["id"]: p for p in store.list_parts()}
                self.assertIn("SP-011", parts)
                self.assertIn("SP-012", parts)
                # 不覆盖存量记录的自有库存数值
                self.assertEqual(parts["SP-001"]["stock"], 9)
            finally:
                if store._conn is not None:
                    store._conn.close()
                store._conn, store.DB_FILE = orig_conn, orig_db

    def test_log_adapter_handles_unstocked_part_safely(self):
        """图谱配件在库存未录入时，log_adapter 不得越界崩溃，且工单写入沙箱库不污染真实数据。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_db, orig_conn = store.DB_FILE, store._conn
            store._conn = None
            store.DB_FILE = Path(tmpdir) / "maint.db"
            try:
                kg = FaultTree()
                msg = log_adapter.parse_and_alert("2026-12-13 10:00:00 ALARM 500 超程", kg)
                self.assertIsNotNone(msg)
                self.assertIn("工单", msg)
            finally:
                if store._conn is not None:
                    store._conn.close()
                store._conn, store.DB_FILE = orig_conn, orig_db


if __name__ == "__main__":
    unittest.main(verbosity=2)
