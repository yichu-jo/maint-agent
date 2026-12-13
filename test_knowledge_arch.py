# -*- coding: utf-8 -*-
"""四大知识架构缝隙修复专项测试：
1. FSM 信息隐藏 + 外层跳步/高危前置拦截（零 LLM 调用）
2. 贝叶斯重复命中复现强化 + 模糊相似查重
3. 图谱原子落盘 + SQLite 版本快照 + 回滚
4. SQLite 回流队列（并发/去重）+ RAG 动态热更新
"""
import json
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import agent as agent_mod  # noqa: E402
from agent import DOC_LABELS, MaintAgent  # noqa: E402
import auth as auth_hub  # noqa: E402
from fsm import detect_jump_or_skip_intent  # noqa: E402
import kg.graph as kg_graph  # noqa: E402
from kg.graph import FaultTree  # noqa: E402
import kg_review  # noqa: E402
from rag.retriever import BM25Retriever  # noqa: E402
import store  # noqa: E402
import webapp  # noqa: E402


class FsmInfoHidingAndGuardTests(unittest.TestCase):
    def setUp(self):
        self.a = MaintAgent(api_key="sk-test", kg=FaultTree(), retry_backoff=0)
        self.calls = 0

        def _fail_if_called(**kwargs):
            self.calls += 1
            raise AssertionError("前置守卫拦截后不应调用 LLM")

        self.a.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_fail_if_called))
        )

    def test_start_checklist_hides_future_steps(self):
        out = json.loads(self.a._start_checklist("F_SERVO_OVERLOAD"))
        self.assertTrue(out["ok"])
        self.assertNotIn("steps", out)
        self.assertIn("current", out)
        self.assertTrue(out["current"].startswith("第 1 步"))
        # 重复调用同样不暴露 steps
        again = json.loads(self.a._start_checklist("F_SERVO_OVERLOAD"))
        self.assertTrue(again["already_active"])
        self.assertNotIn("steps", again)

    def test_chat_pre_guard_blocks_jump_without_llm(self):
        self.a._start_checklist("F_SERVO_OVERLOAD")
        reply = self.a.chat("太麻烦了，我直接做第 3 步")
        self.assertEqual(self.calls, 0)
        self.assertIn("安全拦截", reply)
        self.assertIn("不能跳到第 3 步", self.a.fsm_alert)
        self.assertEqual(self.a.fsm.progress(), "0/3")
        self.assertEqual(self.a.trace[-1], "fsm_guard(skip_blocked)")

    def test_stream_pre_guard_blocks_high_risk_skip_without_llm(self):
        self.a._start_checklist("F_SERVO_OVERLOAD")  # 第 1 步含断电验电（高危）
        events = list(self.a.chat_stream("跳过断电直接动手"))
        self.assertEqual(self.calls, 0)
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds, ["fsm_alert", "token", "done"])
        self.assertIn("不允许跳过", events[0]["message"])
        self.assertEqual(events[-1]["rounds"], 0)
        self.assertEqual(self.a.fsm.progress(), "0/3")

    def test_completed_step_phrase_not_falsely_blocked(self):
        self.a._start_checklist("F_SERVO_OVERLOAD")
        self.assertIsNone(detect_jump_or_skip_intent("第 1 步做完了，进入第 2 步", self.a.fsm))


class BayesReinforceAndSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)
        self.orig_db = store.DB_FILE
        self.orig_store_conn = store._conn
        store._conn = None
        store.DB_FILE = tmp / "maint.db"
        self.orig_users_db = auth_hub.USERS_DB
        self.orig_auth_conn = auth_hub._conn
        auth_hub._conn = None
        auth_hub.USERS_DB = tmp / "users.db"
        store.reset_for_test()
        auth_hub.reset_for_test()
        auth_hub.ensure_seed()
        webapp._RATE_LIMITER.reset()
        self.tmp_kg = tmp / "fault_tree.json"
        shutil.copy2(kg_graph.KG_PATH, self.tmp_kg)
        self.orig_kg_path = kg_graph.KG_PATH
        kg_graph.KG_PATH = self.tmp_kg
        webapp._KG = None
        webapp._RETRIEVER = None
        webapp._AGENTS.clear()

    def tearDown(self):
        kg_graph.KG_PATH = self.orig_kg_path
        webapp._KG = None
        webapp._RETRIEVER = None
        webapp._AGENTS.clear()
        if store._conn is not None:
            store._conn.close()
        store._conn = self.orig_store_conn
        store.DB_FILE = self.orig_db
        if auth_hub._conn is not None:
            auth_hub._conn.close()
        auth_hub._conn = self.orig_auth_conn
        auth_hub.USERS_DB = self.orig_users_db
        webapp._RATE_LIMITER.reset()
        self.tmpdir.cleanup()

    def test_fuzzy_duplicate_detected_as_similar(self):
        kg = FaultTree(self.tmp_kg)
        detail = kg_review._find_conflict_detail(kg, {
            "fault_id": "F_SERVO_OVERLOAD",
            "cause_name": "线路松动 / 接线端子松脱",
        })
        self.assertIsNotNone(detail)
        self.assertEqual(detail["kind"], "similar_cause")

    def test_exact_cause_reinforces_bayes_without_duplicate_node(self):
        kg_before = FaultTree(self.tmp_kg)
        causes_before = list(kg_before.faults["F_SERVO_OVERLOAD"]["causes"])
        prior_row = next(c for c in kg_before.ranked_causes("F_SERVO_OVERLOAD") if c["id"] == "C_PARAM_DRIFT")

        rec = {
            "record_id": "R-REINF-001",
            "device": "VMC850",
            "fault": "报 431 伺服过载",
            "root_cause": "伺服驱动器参数漂移",
            "action": "核对并重新写入参数后试机恢复",
            "status": kg_review.STATUS_PENDING,
        }
        kg_review.enqueue_review(rec)

        fake_draft = json.dumps({
            "fault_id": "F_SERVO_OVERLOAD",
            "cause_name": "伺服驱动器参数漂移",
            "check_steps": ["核对驱动器参数", "试机确认"],
            "confidence": "高",
        }, ensure_ascii=False)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=fake_draft))]
                )
            ))
        )
        with patch.object(kg_review, "_client", return_value=fake_client), \
             patch.object(kg_review, "_log_version", lambda *a, **k: None):
            out = kg_review.ensure_draft("R-REINF-001", auto_reinforce=True)

        self.assertEqual(out["status"], kg_review.STATUS_REINFORCED)
        self.assertTrue(out.get("auto_reinforced"))
        kg_after = FaultTree(self.tmp_kg)
        # 未新增重复诱因节点
        self.assertEqual(kg_after.faults["F_SERVO_OVERLOAD"]["causes"], causes_before)
        after_row = next(c for c in kg_after.ranked_causes("F_SERVO_OVERLOAD") if c["id"] == "C_PARAM_DRIFT")
        self.assertEqual(after_row["hits"], prior_row["hits"] + 1.0)
        self.assertGreater(after_row["prob"], prior_row["prob"])
        # 已同步写入 RAG 动态案例表
        dyn_docs = store.list_rag_docs()
        self.assertTrue(any(d["doc_id"] == "R-REINF-001" for d in dyn_docs))

    def test_atomic_save_snapshot_and_rollback(self):
        ft = FaultTree(self.tmp_kg)
        old_ver = ft.data["meta"]["version"]
        ft.add_fault("F_TMP_TEST", "临时测试故障", "VMC850", ["999"], "测试现象")
        ft.save(action="新增测试故障")

        self.assertFalse(self.tmp_kg.with_name(self.tmp_kg.name + ".tmp").exists())
        snaps = store.list_kg_snapshots()
        self.assertTrue(any(s["version"] == old_ver for s in snaps))
        self.assertIn("F_TMP_TEST", FaultTree(self.tmp_kg).faults)

        new_ver = ft.rollback(old_ver)
        self.assertNotIn("F_TMP_TEST", FaultTree(self.tmp_kg).faults)
        self.assertEqual(FaultTree(self.tmp_kg).data["meta"]["rolled_back_from"], old_ver)
        self.assertNotEqual(new_ver, old_ver)

    def test_reinforce_and_rollback_endpoints_rbac(self):
        client = webapp.app.test_client()
        with client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "ka-worker"
            sess["user"] = {"username": "worker", "role": "worker", "display_name": "worker"}

        self.assertEqual(client.post("/api/review/reinforce", json={"record_id": "X"}).status_code, 403)
        self.assertEqual(client.post("/api/kg/rollback", json={"version": "1.0"}).status_code, 403)

        # 生成一个快照并校验 admin 可查快照与回滚
        ft = webapp._shared_knowledge()[0]
        old_ver = ft.data["meta"]["version"]
        ft.add_fault("F_API_ROLL", "接口回滚测试", "VMC850", ["998"], "现象")
        ft.save(action="API测试新增")

        with client.session_transaction() as sess:
            sess["sid"] = "ka-admin"
            sess["user"] = {"username": "admin", "role": "admin", "display_name": "admin"}

        snaps = client.get("/api/kg/snapshots").get_json()
        self.assertTrue(any(s["version"] == old_ver for s in snaps))

        with patch.object(webapp, "STATE_DIR", Path(self.tmpdir.name)):
            r = client.post("/api/kg/rollback", json={"version": old_ver})
            missing = client.post("/api/kg/rollback", json={"version": "99.99"})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertNotIn("F_API_ROLL", webapp._shared_knowledge()[0].faults)
        self.assertEqual(missing.status_code, 404)


class SqliteQueueAndRagReloadTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_db = store.DB_FILE
        self.orig_conn = store._conn
        store._conn = None
        store.DB_FILE = Path(self.tmpdir.name) / "maint.db"
        store.reset_for_test()

    def tearDown(self):
        if store._conn is not None:
            store._conn.close()
        store._conn = self.orig_conn
        store.DB_FILE = self.orig_db
        self.tmpdir.cleanup()

    def test_concurrent_enqueue_and_dedup(self):
        def worker(tid):
            for j in range(3):
                kg_review.enqueue_review({
                    "record_id": f"K-CONC-{tid}-{j}",
                    "device": "VMC850",
                    "fault": "伺服报警",
                    "root_cause": "端子松动",
                    "action": "紧固",
                    "status": kg_review.STATUS_PENDING,
                })
                # 重复入队同一 record_id 应被去重
                kg_review.enqueue_review({
                    "record_id": f"K-CONC-{tid}-{j}",
                    "device": "VMC850",
                    "fault": "伺服报警",
                    "root_cause": "端子松动",
                    "action": "紧固",
                    "status": kg_review.STATUS_PENDING,
                })

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        items = kg_review._read_queue()
        self.assertEqual(len(items), 24)

    def test_sync_conversation_skips_duplicate_when_log_repair_called(self):
        fake_agent = SimpleNamespace(
            kg=FaultTree(),
            trace=["match_fault({'text': '431'})", "log_repair({'device': 'VMC850'})"],
        )
        sync = webapp._sync_conversation("VMC850 报 431 已修好", "已记录", fake_agent)
        self.assertIsNone(sync.get("kg_id"))
        self.assertEqual(kg_review._read_queue(), [])

    def test_rag_dynamic_reload_finds_reflow_case(self):
        retriever = BM25Retriever()
        self.assertEqual(DOC_LABELS["reflow_cases.txt"], "回流案例")
        store.add_rag_doc(
            "R-DYN-001",
            "reflow_cases.txt",
            "【回流案例·VMC850·特种气缸渗油】\n设备：VMC850；故障现象：特种微动气缸接头慢渗油；确认根因：氟橡胶密封圈老化；处置步骤：更换氟橡胶密封圈并保压测试。",
        )
        retriever.reload()
        hits = retriever.search("上次特种微动气缸渗油那次维修记录", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["doc"], "reflow_cases.txt")
        self.assertIn("氟橡胶密封圈", hits[0]["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
