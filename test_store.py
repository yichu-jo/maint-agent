# -*- coding: utf-8 -*-
"""SQLite 存储层测试：增删查 / 排序 / 迁移幂等 / 并发写安全。"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import store


class StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._old_db = store.DB_FILE
        cls._old_conn = store._conn
        store._conn = None
        store.DB_FILE = Path(cls._tmpdir.name) / "maint.db"

    @classmethod
    def tearDownClass(cls):
        if store._conn is not None:
            store._conn.close()
        store._conn = cls._old_conn
        store.DB_FILE = cls._old_db
        cls._tmpdir.cleanup()

    def setUp(self):
        store.reset_for_test()
        store._connect()   # 重新走一遍建表（迁移标记已清，但旧 JSON 已在首连时迁过——
        # reset 清掉数据后，本测试类用纯插入验证 CRUD；迁移幂等单测见下）

    def test_workorder_crud(self):
        order = {"工单号": "WO-20261209-001", "创建时间": "2026-12-09 10:00",
                 "设备": "VMC850", "优先级": "高", "状态": "待处理"}
        store.add_workorder(order)
        self.assertEqual(store.list_workorders()[0]["工单号"], "WO-20261209-001")
        self.assertTrue(store.delete_workorder("WO-20261209-001"))
        self.assertFalse(store.delete_workorder("WO-20261209-001"))   # 删过的不再存在
        self.assertEqual(store.list_workorders(), [])

    def test_workorder_ordering_newest_first(self):
        for no in ("WO-20261207-001", "WO-20261208-001", "WO-20261208-002"):
            store.add_workorder({"工单号": no, "创建时间": "", "优先级": "中", "状态": "待处理"})
        self.assertEqual([o["工单号"] for o in store.list_workorders()],
                         ["WO-20261208-002", "WO-20261208-001", "WO-20261207-001"])

    def test_repair_records(self):
        store.add_repair({"id": "R-20261209-001", "date": "2026-12-09", "device": "VMC850",
                          "fault": "伺服过载", "root_cause": "x", "action": "y",
                          "downtime_minutes": 30})
        recs = store.list_repairs()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["downtime_minutes"], 30)
        self.assertEqual(recs[0]["root_cause"], "x")

    def test_conv_parts_delete(self):
        store.add_conv_part({"id": "CP-1", "time": "2026-12-09 10:00",
                             "device": "VMC650", "fault": "f", "parts": []})
        self.assertEqual(len(store.list_conv_parts()), 1)
        self.assertTrue(store.delete_conv_part("CP-1"))
        self.assertFalse(store.delete_conv_part("CP-1"))

    def test_concurrent_writes_serialized(self):
        """并发 8 线程各写 5 条工单：WAL+锁串行化，最终 40 条一条不少。"""
        def writer(i):
            for j in range(5):
                store.add_workorder({"工单号": f"WO-20261209-{i:02d}{j}",
                                     "创建时间": "", "优先级": "中", "状态": "待处理"})
        threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(len(store.list_workorders()), 40)

    def test_migration_idempotent(self):
        """迁移标记存在时重连不重复导入。"""
        # 当前连接已建表并打过迁移标记（首次 _connect 时），再触发一次 _migrate_legacy
        store._migrate_legacy()
        with store._lock:
            marks = store._conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0]
        self.assertEqual(marks, 4)   # 四类数据各一个标记，无重复

    def test_agent_session_crud(self):
        self.assertIsNone(store.load_session_state("missing"))
        state = {
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "报 431"}],
            "fsm": {"session_id": "S-1", "fault_id": "F_SERVO_OVERLOAD", "steps": [{"no": 1, "text": "断电", "status": "pending"}], "cursor": 0, "state": "in_progress"},
        }
        store.save_session_state("sid-1", state, username="worker")
        self.assertEqual(store.count_sessions(), 1)
        loaded = store.load_session_state("sid-1")
        self.assertEqual(loaded["messages"][1]["content"], "报 431")
        self.assertEqual(loaded["fsm"]["fault_id"], "F_SERVO_OVERLOAD")
        self.assertTrue(store.delete_session_state("sid-1"))
        self.assertIsNone(store.load_session_state("sid-1"))
        self.assertEqual(store.count_sessions(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
