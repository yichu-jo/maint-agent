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

    def test_frontend_quote_escaping_and_docker_hybrid_rag(self):
        """前端 escapeHtml 必须转义单双引号且动态按钮用 dataset 传参；Dockerfile 默认启用 hybrid_local。"""
        import re
        static_dir = Path(__file__).parent / "static"
        for page in sorted(static_dir.glob("*.html")):
            html = page.read_text(encoding="utf-8")
            if "function escapeHtml" in html:
                self.assertNotIn("d.textContent = s; return d.innerHTML", html, page.name)
                self.assertIn("&#39;", html, page.name)
            # 严禁在 onclick 等内联 JS 字符串字面量中直接拼接 '${esc(...)}' 或 '${escapeHtml(...)}'
            self.assertIsNone(
                re.search(r"""on(?:click|change)\s*=\s*"[^"]*'\$\{(?:esc|escapeHtml)\(""", html),
                f"{page.name} 存在内联事件引号逃逸风险",
            )
        dockerfile = (Path(__file__).parent / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ENV MAINT_RAG_MODE=hybrid_local", dockerfile)

    def test_log_repair_spawns_draft_and_pending_draft_rbac_and_upload_limits(self):
        """log_repair 自动触发草案线程；/api/pending/draft 强制 admin+限流；点检照片防穿越且保图；上传超限返 JSON 413。"""
        import io
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_store = store.swap_db_for_test(tmp / "maint.db")
            orig_auth = auth_hub.swap_db_for_test(tmp / "users.db")
            orig_limit = webapp.app.config.get("MAX_CONTENT_LENGTH")
            webapp._RATE_LIMITER.reset()
            try:
                auth_hub.ensure_seed()
                spawned = []
                fake_agent = SimpleNamespace(
                    kg=SimpleNamespace(match_fault=lambda _t: None),
                    trace=[],
                    citations=[],
                    messages=[
                        {"role": "user", "content": "旧轮次"},
                        {"role": "tool", "content": "维修记录已入库：R-20260101-999（旧）"},
                        {"role": "user", "content": "修好了，端子紧固后恢复"},
                        {"role": "assistant", "content": "", "tool_calls": []},
                        {"role": "tool", "content": "维修记录已入库：R-20261219-001（设备 VMC850）"},
                        {"role": "assistant", "content": "已为您登记 R-20261219-001"},
                    ],
                )
                fake_agent.chat = lambda _m: (
                    fake_agent.trace.append("log_repair({'device': 'VMC850'})")
                    or "已为您登记 R-20261219-001"
                )
                fake_agent.trace.append("log_repair({'device': 'VMC850'})")
                self.assertEqual(webapp._extract_turn_repair_ids(fake_agent), ["R-20261219-001"])

                c = webapp.app.test_client()
                with c.session_transaction() as sess:
                    sess["auth"] = True
                    sess["sid"] = "worker-sess"
                    sess["user"] = {"username": "worker", "role": "worker", "display_name": "工人"}

                with patch.object(webapp, "get_agent", return_value=fake_agent), \
                     patch.object(webapp, "_spawn_draft_worker", side_effect=lambda _fn, rid: spawned.append(rid)):
                    r_chat = c.post("/api/chat", json={"message": "修好了"})
                self.assertEqual(r_chat.status_code, 200)
                self.assertEqual(spawned, ["R-20261219-001"])

                # worker 访问 /api/pending/draft 必须 403
                self.assertEqual(c.post("/api/pending/draft", json={"record_id": "R-1"}).status_code, 403)

                # 点检照片路径穿越/非图片拦截，且单纯切换勾选不丢失既有合法照片
                with patch.object(webapp, "STATE_DIR", tmp):
                    bad1 = c.post("/api/maint/checklist/toggle", json={"item_id": "CK1", "checked": True, "photo": "../evil.png"})
                    bad2 = c.post("/api/maint/checklist/toggle", json={"item_id": "CK1", "checked": True, "photo": "xss.html"})
                    self.assertEqual(bad1.status_code, 400)
                    self.assertEqual(bad2.status_code, 400)
                    ok1 = c.post("/api/maint/checklist/toggle", json={"item_id": "CK1", "checked": True, "photo": "20261219_abc123.jpg", "note": "现场实拍"})
                    self.assertEqual(ok1.status_code, 200)
                    ok2 = c.post("/api/maint/checklist/toggle", json={"item_id": "CK1", "checked": False})
                    self.assertEqual(ok2.status_code, 200)
                    ck_items = {it["id"]: it for it in c.get("/api/maint/checklist").get_json()["items"]}
                    self.assertEqual(ck_items["CK1"]["photo"], "20261219_abc123.jpg")
                    self.assertEqual(ck_items["CK1"]["note"], "现场实拍")

                # 上传超 MAX_CONTENT_LENGTH 返回可读 JSON 413
                webapp.app.config["MAX_CONTENT_LENGTH"] = 1024
                big = c.post("/api/upload", data={"file": (io.BytesIO(b"x" * 2048), "big.jpg")}, content_type="multipart/form-data")
                self.assertEqual(big.status_code, 413)
                self.assertIn("过大", big.get_json()["error"])

                # admin 调用 /api/pending/draft 受滑动窗口限流保护
                with c.session_transaction() as sess:
                    sess["sid"] = "admin-draft-rl"
                    sess["user"] = {"username": "admin", "role": "admin", "display_name": "管理员"}
                with patch.object(webapp, "DRAFT_RATE_LIMIT", 1), \
                     patch.object(webapp, "ensure_draft", return_value=None):
                    self.assertEqual(c.post("/api/pending/draft", json={"record_id": "NO_SUCH"}).status_code, 404)
                    rl = c.post("/api/pending/draft", json={"record_id": "NO_SUCH"})
                    self.assertEqual(rl.status_code, 429)
            finally:
                webapp.app.config["MAX_CONTENT_LENGTH"] = orig_limit
                webapp._RATE_LIMITER.reset()
                store.restore_db_for_test(orig_store)
                auth_hub.restore_db_for_test(orig_auth)

    def test_cause_reparent_numeric_validation_vision_cache_and_agent_edge_cases(self):
        """诱因跨故障迁移、prob=0 与非法数值校验、视觉码表缓存热失效、限流桶淘汰与 Agent 空回复/满轮兜底。"""
        from types import SimpleNamespace
        import vision

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_kg = tmp / "fault_tree.json"
            shutil.copy2(kg_graph.KG_PATH, tmp_kg)
            orig_kg, orig_ret = webapp._KG, webapp._RETRIEVER
            orig_kg_path = kg_graph.KG_PATH
            orig_ft_vision = vision.FAULT_TREE_PATH
            orig_store = store.swap_db_for_test(tmp / "maint.db")
            orig_auth = auth_hub.swap_db_for_test(tmp / "users.db")
            kg_graph.KG_PATH = tmp_kg
            vision.FAULT_TREE_PATH = tmp_kg
            vision.invalidate_code_table()
            webapp._KG = None
            webapp._RETRIEVER = None
            try:
                auth_hub.ensure_seed()
                c = webapp.app.test_client()
                with c.session_transaction() as sess:
                    sess["auth"] = True
                    sess["sid"] = "admin-edge"
                    sess["user"] = {"username": "admin", "role": "admin", "display_name": "管理员"}

                with patch.object(webapp, "STATE_DIR", tmp):
                    # 先预热视觉码表，再新增带新报警码 M987 的故障，验证缓存自动失效刷新
                    self.assertNotIn("M987", vision.alarm_code_table())
                    rf = c.post("/api/kg/fault/save", json={"name": "测试空诱因故障", "device": "CK6140", "alarm_codes": "M987"})
                    self.assertEqual(rf.status_code, 200)
                    new_fid = rf.get_json()["id"]
                    self.assertIn("M987", vision.alarm_code_table())

                    # 空诱因故障在 log_adapter 中不空指针，且生成待排查确认工单
                    alert_txt = log_adapter.parse_and_alert("2026-12-19 ALARM M987 异常", webapp._shared_knowledge()[0])
                    self.assertIn("工单已生成", alert_txt)
                    self.assertEqual(store.list_workorders()[0]["初步判断原因"], "待排查确认")

                    # 非法数值返回 400；prob=0 不被吞为 0.1；负库存钳制为 0
                    self.assertEqual(c.post("/api/kg/cause/save", json={"fault_id": new_fid, "name": "c", "prob": "abc"}).status_code, 400)
                    self.assertEqual(c.post("/api/kg/part/save", json={"name": "p", "stock": "abc"}).status_code, 400)
                    rp = c.post("/api/kg/part/save", json={"name": "测试备件", "stock": -5})
                    self.assertEqual(rp.status_code, 200)
                    self.assertEqual(webapp._shared_knowledge()[0].parts[rp.get_json()["id"]]["stock"], 0)

                    rc = c.post("/api/kg/cause/save", json={"fault_id": new_fid, "name": "可迁移诱因", "prob": 0, "check_steps": ["步骤1", "步骤2"]})
                    cid = rc.get_json()["id"]
                    self.assertEqual(webapp._shared_knowledge()[0].causes[cid]["prob"], 0.0)
                    self.assertIn(cid, webapp._shared_knowledge()[0].faults[new_fid]["causes"])

                    # 修改诱因所属故障到 F_LUB_PRESSURE，旧故障自动移除、新故障自动挂载
                    rc_move = c.post("/api/kg/cause/save", json={"id": cid, "fault_id": "F_LUB_PRESSURE", "name": "可迁移诱因", "prob": 0.25, "check_steps": ["步骤1", "步骤2"]})
                    self.assertEqual(rc_move.status_code, 200)
                    self.assertNotIn(cid, webapp._shared_knowledge()[0].faults[new_fid]["causes"])
                    self.assertIn(cid, webapp._shared_knowledge()[0].faults["F_LUB_PRESSURE"]["causes"])

                    # 原子 JSON 写入不残留 .tmp
                    self.assertEqual(list(tmp.glob("*.tmp")), [])
            finally:
                vision.FAULT_TREE_PATH = orig_ft_vision
                vision.invalidate_code_table()
                store.restore_db_for_test(orig_store)
                auth_hub.restore_db_for_test(orig_auth)
                kg_graph.KG_PATH = orig_kg_path
                webapp._KG = orig_kg
                webapp._RETRIEVER = orig_ret

        # 限流器桶上限控制
        rl = webapp._RateLimiter()
        for i in range(webapp._RATE_BUCKETS_MAX + 50):
            rl.allow(f"sid-{i}", 5)
        self.assertLessEqual(len(rl._buckets), webapp._RATE_BUCKETS_MAX)

        # MaintAgent: msg.content=None 转空串，max_rounds 耗尽追加 assistant 历史
        ag = MaintAgent(api_key="sk-fake")
        none_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=None))], usage=None)
        with patch.object(ag, "_call_llm", return_value=none_resp):
            self.assertEqual(ag.chat("你好"), "")
            self.assertEqual(ag.messages[-1], {"role": "assistant", "content": ""})

        tc_obj = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="step_progress", arguments="{}"),
            model_dump=lambda: {"id": "call_1", "type": "function", "function": {"name": "step_progress", "arguments": "{}"}},
        )
        loop_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc_obj]))], usage=None)
        with patch.object(ag, "_call_llm", return_value=loop_resp):
            out = ag.chat("查进度", max_rounds=1)
            self.assertIn("最大工具调用轮数", out)
            self.assertEqual(ag.messages[-1], {"role": "assistant", "content": out})


if __name__ == "__main__":
    unittest.main(verbosity=2)
