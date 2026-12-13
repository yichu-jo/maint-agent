# -*- coding: utf-8 -*-
"""阶段一企业化升级测试：上下文裁剪 / 备用模型 Fallback / SSE 流式 / RBAC / 上传安全 / 限流。"""
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import agent as agent_mod  # noqa: E402
from agent import MaintAgent  # noqa: E402
import auth as auth_hub  # noqa: E402
from kg.graph import FaultTree  # noqa: E402
import observability  # noqa: E402
import webapp  # noqa: E402


def _chunk(content=None, tool_calls=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choices = [SimpleNamespace(delta=delta)] if (content is not None or tool_calls is not None) else []
    return SimpleNamespace(choices=choices, usage=usage)


def _tc_delta(index, tc_id=None, name=None, arguments=None):
    fn = SimpleNamespace(name=name, arguments=arguments) if (name is not None or arguments is not None) else None
    return SimpleNamespace(index=index, id=tc_id, function=fn)


def _parse_sse(raw_bytes: bytes) -> list[tuple[str, dict]]:
    text = raw_bytes.decode("utf-8")
    events = []
    for frame in text.strip().split("\n\n"):
        if not frame.strip():
            continue
        ev_name, data_lines = "message", []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class ContextTrimTests(unittest.TestCase):
    def setUp(self):
        self.a = MaintAgent(api_key="sk-test", max_history_turns=2, max_context_chars=24000, retry_backoff=0)

    def test_trim_by_turns_keeps_system_and_tool_pairs(self):
        # 轮次 1（含工具调用对）
        self.a.messages.append({"role": "user", "content": "第1轮报修"})
        self.a.messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "match_fault", "arguments": "{}"}}],
        })
        self.a.messages.append({"role": "tool", "tool_call_id": "c1", "content": "result-1"})
        self.a.messages.append({"role": "assistant", "content": "第1轮回复"})
        # 轮次 2（含工具调用对）
        self.a.messages.append({"role": "user", "content": "第2轮跟进"})
        self.a.messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_causes", "arguments": "{}"}}],
        })
        self.a.messages.append({"role": "tool", "tool_call_id": "c2", "content": "result-2"})
        self.a.messages.append({"role": "assistant", "content": "第2轮回复"})
        # 轮次 3
        self.a.messages.append({"role": "user", "content": "第3轮确认"})
        self.a.messages.append({"role": "assistant", "content": "第3轮回复"})

        dropped = self.a._trim_messages()
        self.assertEqual(dropped, 1)
        self.assertEqual(self.a.messages[0]["role"], "system")
        contents = [m.get("content") for m in self.a.messages[1:]]
        self.assertNotIn("第1轮报修", contents)
        self.assertNotIn("result-1", contents)
        # 第2轮工具调用与 tool 返回必须成对完整保留
        self.assertEqual(self.a.messages[1]["content"], "第2轮跟进")
        self.assertEqual(self.a.messages[2]["role"], "assistant")
        self.assertEqual(self.a.messages[3]["role"], "tool")
        self.assertEqual(self.a.messages[3]["tool_call_id"], "c2")

    def test_trim_by_char_budget_keeps_at_least_latest_turn(self):
        a = MaintAgent(api_key="sk-test", max_history_turns=10, max_context_chars=2600, retry_backoff=0)
        a.messages.append({"role": "user", "content": "旧问题" + "A" * 1500})
        a.messages.append({"role": "assistant", "content": "旧回答" + "B" * 1500})
        a.messages.append({"role": "user", "content": "新问题"})
        a.messages.append({"role": "assistant", "content": "新回答"})

        dropped = a._trim_messages()
        self.assertEqual(dropped, 1)
        self.assertEqual([m.get("content") for m in a.messages[1:]], ["新问题", "新回答"])


class FallbackTests(unittest.TestCase):
    def test_fallback_model_called_when_primary_fails(self):
        class BrokenClient:
            def __init__(self):
                self.calls = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                self.calls += 1
                raise TimeoutError("primary timeout")

        class HealthyFallback:
            def __init__(self):
                self.models = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                self.models.append(kwargs.get("model"))
                msg = SimpleNamespace(content="备用模型回复成功", tool_calls=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg)],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )

        fb = HealthyFallback()
        a = MaintAgent(api_key="sk-test", retry_backoff=0, fallback_client=fb, fallback_model="deepseek-reasoner")
        broken = BrokenClient()
        a.client = broken

        reply = a.chat("VMC850 报 431")
        self.assertEqual(reply, "备用模型回复成功")
        self.assertEqual(broken.calls, 3)
        self.assertEqual(fb.models, ["deepseek-reasoner"])


class ChatStreamTests(unittest.TestCase):
    def test_chat_stream_tool_assembly_and_fsm_alert(self):
        a = MaintAgent(api_key="sk-test", kg=FaultTree(), retry_backoff=0)
        round_calls = {"n": 0}

        def fake_create(**kwargs):
            round_calls["n"] += 1
            if round_calls["n"] == 1:
                return iter([
                    _chunk(tool_calls=[
                        _tc_delta(0, tc_id="tc_1", name="match_fault", arguments='{"text":'),
                        _tc_delta(1, tc_id="tc_2", name="start_checklist", arguments='{"fault_id":'),
                        _tc_delta(2, tc_id="tc_3", name="confirm_step", arguments='{"step_no":'),
                    ]),
                    _chunk(tool_calls=[
                        _tc_delta(0, arguments='"431"}'),
                        _tc_delta(1, arguments='"F_SERVO_OVERLOAD"}'),
                        _tc_delta(2, arguments="3}"),
                    ]),
                    _chunk(usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20)),
                ])
            return iter([
                _chunk(content="不能跳步，"),
                _chunk(content="请先完成第 1 步。"),
                _chunk(usage=SimpleNamespace(prompt_tokens=80, completion_tokens=15)),
            ])

        a.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        before_calls = observability.usage_snapshot()["calls"]
        events = list(a.chat_stream("报 431，直接做第 3 步"))

        kinds = [e["type"] for e in events]
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_end", kinds)
        self.assertIn("fsm_alert", kinds)
        self.assertIn("token", kinds)
        self.assertEqual(kinds[-1], "done")

        # fsm_alert 必须在最后一个 token 之前（紧随 confirm_step 拦截实时抛出）
        self.assertLess(kinds.index("fsm_alert"), kinds.index("token"))
        done = events[-1]
        self.assertEqual(done["reply"], "不能跳步，请先完成第 1 步。")
        self.assertGreaterEqual(done["ttft_ms"], 0)
        self.assertEqual(done["rounds"], 2)
        self.assertEqual(len(a.trace), 3)
        self.assertEqual(a.messages[-1], {"role": "assistant", "content": "不能跳步，请先完成第 1 步。"})
        self.assertEqual(observability.usage_snapshot()["calls"], before_calls + 2)


class SseEndpointTests(unittest.TestCase):
    def setUp(self):
        webapp._RATE_LIMITER.reset()
        self.client = webapp.app.test_client()

    def tearDown(self):
        webapp._RATE_LIMITER.reset()

    def test_stream_requires_login(self):
        r = self.client.post("/api/chat/stream", json={"message": "431"})
        self.assertEqual(r.status_code, 302)

    def test_stream_endpoint_sse_frames(self):
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "sse-test"
            sess["user"] = {"username": "worker", "role": "worker", "display_name": "张师傅"}

        fake_agent = SimpleNamespace(
            trace=[],
            citations=[{"kind": "graph", "label": "故障图谱", "title": "伺服过载", "excerpt": "先断电"}],
            step={"current_step": "断电验电后检查端子。", "risk_reminder": "断电验电"},
            fsm_snapshot={"state": "in_progress", "progress": "0/3"},
            fsm_alert=None,
            kg=SimpleNamespace(match_fault=lambda text: None),
            chat_stream=lambda msg: iter([
                {"type": "tool_start", "name": "match_fault", "args": {"text": msg}},
                {"type": "tool_end", "name": "match_fault", "preview": "ok"},
                {"type": "token", "text": "第 1 步："},
                {"type": "token", "text": "断电验电后检查端子。"},
                {"type": "done", "reply": "第 1 步：断电验电后检查端子。", "ttft_ms": 12, "rounds": 2},
            ]),
        )

        with patch.object(webapp, "get_agent", return_value=fake_agent):
            resp = self.client.post("/api/chat/stream", json={"message": "VMC850 报 431"})

        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.content_type)
        frames = _parse_sse(resp.data)
        names = [name for name, _ in frames]
        self.assertEqual(names, ["tool_start", "tool_end", "token", "token", "final"])
        final = frames[-1][1]
        self.assertEqual(final["reply"], "第 1 步：断电验电后检查端子。")
        self.assertEqual(final["ttft_ms"], 12)
        self.assertTrue(final["step"]["has_step"])
        self.assertEqual(len(final["citations"]), 1)
        self.assertEqual(final["fsm"]["progress"], "0/3")


class SecurityHardeningTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_users_db = auth_hub.USERS_DB
        self._old_auth_conn = auth_hub._conn
        auth_hub._conn = None
        auth_hub.USERS_DB = Path(self._tmpdir.name) / "users.db"
        auth_hub.reset_for_test()
        auth_hub.ensure_seed()
        webapp._RATE_LIMITER.reset()
        self.client = webapp.app.test_client()

    def tearDown(self):
        if auth_hub._conn is not None:
            auth_hub._conn.close()
        auth_hub._conn = self._old_auth_conn
        auth_hub.USERS_DB = self._old_users_db
        self._tmpdir.cleanup()
        webapp._RATE_LIMITER.reset()

    def _login_as(self, role: str):
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = f"sec-{role}"
            sess["user"] = {"username": role, "role": role, "display_name": role}

    def test_kg_write_endpoints_require_admin(self):
        import shutil
        import tempfile
        import kg.graph as kg_graph

        self._login_as("worker")
        json_endpoints = [
            ("/api/kg/fault/delete", {"id": "F_NOT_EXIST"}),
            ("/api/kg/cause/save", {"fault_id": "F_NOT_EXIST", "name": "x"}),
            ("/api/kg/cause/delete", {"id": "C_NOT_EXIST"}),
            ("/api/kg/part/save", {"name": "x"}),
            ("/api/kg/part/delete", {"id": "P_NOT_EXIST"}),
            ("/api/kg/docs/delete", {"id": "D_NOT_EXIST"}),
        ]
        for ep, body in json_endpoints:
            r = self.client.post(ep, json=body)
            self.assertEqual(r.status_code, 403, f"worker 应被拦截：{ep}")
        for ep in ("/api/kg/docs/upload", "/api/kg/import"):
            r = self.client.post(ep, data={})
            self.assertEqual(r.status_code, 403, f"worker 应被拦截：{ep}")

        # 切到 admin 后不再返回 403（在临时沙盒中验证，不污染真实图谱）
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_kg = Path(tmpdir) / "fault_tree.json"
            shutil.copy2(kg_graph.KG_PATH, tmp_kg)
            orig_kg = webapp._KG
            orig_ret = webapp._RETRIEVER
            webapp._KG = None
            webapp._RETRIEVER = None
            try:
                with patch.object(kg_graph, "KG_PATH", tmp_kg), \
                     patch.object(webapp, "STATE_DIR", Path(tmpdir)):
                    self._login_as("admin")
                    for ep, body in json_endpoints:
                        r = self.client.post(ep, json=body)
                        self.assertNotEqual(r.status_code, 403, f"admin 不应被拒：{ep}")
                    for ep in ("/api/kg/docs/upload", "/api/kg/import"):
                        r = self.client.post(ep, data={})
                        self.assertNotEqual(r.status_code, 403, f"admin 不应被拒：{ep}")
            finally:
                webapp._KG = orig_kg
                webapp._RETRIEVER = orig_ret

    def test_upload_extension_whitelist_and_nosniff(self):
        self._login_as("worker")
        bad_html = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"<script>alert(1)</script>"), "xss.html")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_html.status_code, 400)

        bad_js = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"alert(1)"), "evil.js")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_js.status_code, 400)

        ok_txt = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"hello log"), "note.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_txt.status_code, 200)
        uploaded_name = ok_txt.get_json()["file"]
        try:
            dl = self.client.get(f"/uploads/{uploaded_name}")
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertIn("attachment", dl.headers.get("Content-Disposition", ""))
            dl.close()
        finally:
            (webapp.UPLOAD_DIR / uploaded_name).unlink(missing_ok=True)

        ok_png = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"\x89PNG\r\n\x1a\n"), "pic.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_png.status_code, 200)
        png_name = ok_png.get_json()["file"]
        try:
            dl_png = self.client.get(f"/uploads/{png_name}")
            self.assertEqual(dl_png.status_code, 200)
            self.assertEqual(dl_png.headers.get("X-Content-Type-Options"), "nosniff")
            dl_png.close()
        finally:
            (webapp.UPLOAD_DIR / png_name).unlink(missing_ok=True)

    def test_chat_rate_limit_returns_429(self):
        self._login_as("worker")
        fake_agent = SimpleNamespace(
            trace=[], citations=[], step=None, fsm_snapshot=None, fsm_alert=None,
            kg=SimpleNamespace(match_fault=lambda text: None),
            chat=lambda msg: "ok",
        )
        with patch.object(webapp, "CHAT_RATE_LIMIT", 2), \
             patch.object(webapp, "get_agent", return_value=fake_agent):
            r1 = self.client.post("/api/chat", json={"message": "1"})
            r2 = self.client.post("/api/chat", json={"message": "2"})
            r3 = self.client.post("/api/chat", json={"message": "3"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)

    def test_non_chat_get_apis_work_without_deepseek_key(self):
        """回归：非对话 GET 接口无需 DEEPSEEK_API_KEY，也不应向 _AGENTS 池误塞新会话。"""
        import os
        self._login_as("worker")
        webapp._AGENTS.clear()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False), \
             patch("agent._load_api_key", return_value=None):
            for path in (
                "/api/dashboard",
                "/api/kg",
                "/api/kg/learning/F_SERVO_OVERLOAD",
                "/api/fsm",
                "/api/history",
            ):
                r = self.client.get(path)
                self.assertEqual(r.status_code, 200, f"{path} failed without DEEPSEEK_API_KEY")
        self.assertEqual(len(webapp._AGENTS), 0)

    def test_https_iframe_session_cookie_attributes(self):
        r_http = self.client.post("/login", data={"username": "admin", "password": "admin123"})
        self.assertEqual(r_http.status_code, 302)
        cookies_http = [c for c in r_http.headers.getlist("Set-Cookie") if c.startswith("session=")]
        self.assertEqual(len(cookies_http), 1)
        self.assertIn("HttpOnly", cookies_http[0])
        self.assertIn("SameSite=Lax", cookies_http[0])
        self.assertNotIn("Secure", cookies_http[0])
        self.assertNotIn("Partitioned", cookies_http[0])

        c_https = webapp.app.test_client()
        r_https = c_https.post(
            "/login",
            data={"username": "admin", "password": "admin123"},
            headers={"X-Forwarded-Proto": "https"},
        )
        self.assertEqual(r_https.status_code, 302)
        cookies_https = [c for c in r_https.headers.getlist("Set-Cookie") if c.startswith("session=")]
        self.assertEqual(len(cookies_https), 1)
        self.assertIn("HttpOnly", cookies_https[0])
        self.assertIn("SameSite=None", cookies_https[0])
        self.assertIn("Secure", cookies_https[0])
        self.assertIn("Partitioned", cookies_https[0])

    def test_api_me_and_logout(self):
        c = webapp.app.test_client()
        r_login = c.post("/login", data={"username": "admin", "password": "admin123"})
        self.assertEqual(r_login.status_code, 302)
        me_admin = c.get("/api/me")
        self.assertEqual(me_admin.status_code, 200)
        d_admin = me_admin.get_json()
        self.assertEqual(d_admin["username"], "admin")
        self.assertEqual(d_admin["role"], "admin")
        self.assertEqual(d_admin["role_label"], "管理员")

        r_logout = c.get("/logout")
        self.assertEqual(r_logout.status_code, 302)
        self.assertEqual(r_logout.headers.get("Location"), "/login")
        self.assertEqual(c.get("/api/me").status_code, 302)

        r_worker = c.post("/login", data={"username": "worker", "password": "worker123"})
        self.assertEqual(r_worker.status_code, 302)
        d_worker = c.get("/api/me").get_json()
        self.assertEqual(d_worker["role"], "worker")
        self.assertEqual(d_worker["role_label"], "工人")

        r_post_logout = c.post("/logout", headers={"Accept": "application/json"})
        self.assertEqual(r_post_logout.status_code, 200)
        self.assertEqual(r_post_logout.get_json(), {"ok": True})
        self.assertEqual(c.get("/api/me").status_code, 302)

    def test_favicon_no_404(self):
        c = webapp.app.test_client()
        r = c.get("/favicon.ico")
        self.assertEqual(r.status_code, 204)


class SessionPersistenceTests(unittest.TestCase):
    def test_chat_and_fsm_survive_agent_cache_eviction_and_restart(self):
        import os
        import tempfile
        import store
        from kg.graph import FaultTree

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kg_copy = tmp / "fault_tree.json"
            kg_copy.write_text((Path(__file__).parent / "kg" / "fault_tree.json").read_text(encoding="utf-8"), encoding="utf-8")
            old_db = store.DB_FILE
            old_conn = store._conn
            store._conn = None
            store.DB_FILE = tmp / "maint.db"
            try:
                with patch.object(webapp, "STATE_DIR", tmp):
                    a1 = MaintAgent(api_key="test-key", kg=FaultTree(kg_copy))

                    def fake_create(**kwargs):
                        msgs = kwargs["messages"]
                        if msgs[-1]["role"] == "user":
                            return SimpleNamespace(
                                choices=[SimpleNamespace(message=SimpleNamespace(
                                    content="",
                                    tool_calls=[SimpleNamespace(
                                        id="call_start",
                                        model_dump=lambda: {
                                            "id": "call_start", "type": "function",
                                            "function": {"name": "start_checklist", "arguments": '{"fault_id": "F_SERVO_OVERLOAD"}'},
                                        },
                                        function=SimpleNamespace(name="start_checklist", arguments='{"fault_id": "F_SERVO_OVERLOAD"}'),
                                    )],
                                ))],
                                usage=None,
                            )
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content="请先做第1步：断电验电后查端子。", tool_calls=None))],
                            usage=None,
                        )

                    a1.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
                    webapp._AGENTS.clear()

                    c = webapp.app.test_client()
                    with c.session_transaction() as sess:
                        sess["auth"] = True
                        sess["sid"] = "persist-sid-1"
                        sess["user"] = {"username": "worker", "role": "worker", "display_name": "张师傅"}

                    webapp._AGENTS["persist-sid-1"] = a1
                    r_chat = c.post("/api/chat", json={"message": "VMC850 报 431"})
                    self.assertEqual(r_chat.status_code, 200)
                    self.assertIsNotNone(store.load_session_state("persist-sid-1"))

                    # 模拟进程重启 / 会话池缓存被清空：无缓存 Agent 且无 API Key 时，/api/history 与 /api/fsm 仍从 SQLite 恢复
                    webapp._AGENTS.clear()
                    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False), \
                         patch("agent._load_api_key", return_value=None):
                        hist = c.get("/api/history").get_json()
                        self.assertEqual(len(hist["messages"]), 2)
                        self.assertEqual(hist["messages"][-1]["text"], "请先做第1步：断电验电后查端子。")
                        fsm_res = c.get("/api/fsm").get_json()
                        self.assertIsNotNone(fsm_res["fsm"])
                        self.assertEqual(fsm_res["fsm"]["fault_id"], "F_SERVO_OVERLOAD")
                        self.assertEqual(fsm_res["fsm"]["progress"], "0/3")

                        # /api/chat/stream 对 FSM 的跳步拦截在恢复后的 Agent 上同样生效
                        with patch("agent._load_api_key", return_value="test-key"):
                            resp_jump = c.post("/api/chat/stream", json={"message": "直接做第 3 步"})
                            self.assertEqual(resp_jump.status_code, 200)
                            frames = _parse_sse(resp_jump.data)
                            self.assertIn("fsm_alert", [n for n, _ in frames])

                    # 重置会话清理 SQLite 持久化记录
                    r_reset = c.post("/api/reset")
                    self.assertEqual(r_reset.status_code, 200)
                    self.assertIsNone(store.load_session_state("persist-sid-1"))
                    self.assertEqual(c.get("/api/history").get_json()["messages"], [])
                    self.assertIsNone(c.get("/api/fsm").get_json()["fsm"])
            finally:
                if store._conn is not None:
                    store._conn.close()
                store._conn = old_conn
                store.DB_FILE = old_db
                webapp._AGENTS.clear()


class FrontendScriptSyntaxTests(unittest.TestCase):
    def test_index_sse_patterns_and_inline_js_syntax(self):
        import re
        import shutil
        import subprocess
        import tempfile

        static_dir = Path(__file__).parent / "static"
        index_html = (static_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn(r"raw.split(/\r?\n/)", index_html)
        self.assertIn(r'dataLines.join("\n")', index_html)
        self.assertIn(r"buf.split(/\r?\n\r?\n/)", index_html)

        node_bin = shutil.which("node")
        if not node_bin:
            return
        for page in sorted(static_dir.glob("*.html")):
            html = page.read_text(encoding="utf-8")
            for idx, js in enumerate(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S | re.I), 1):
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                    tf.write(js)
                    tmp_path = Path(tf.name)
                try:
                    proc = subprocess.run([node_bin, "--check", str(tmp_path)],
                                          capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 0, f"{page.name} script#{idx} JS syntax error: {proc.stderr}")
                finally:
                    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
