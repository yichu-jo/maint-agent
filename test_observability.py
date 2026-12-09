# -*- coding: utf-8 -*-
"""可观测与健康检查测试：/api/health 免登录 / 访问日志 / LLM 计量。"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

import observability  # noqa: E402
import webapp  # noqa: E402


class HealthTests(unittest.TestCase):
    def setUp(self):
        webapp._AGENTS.clear()
        self.client = webapp.app.test_client()

    def test_health_exempt_from_login_gate(self):
        """未登录也能拿到健康检查（探针用途），且返回 ok。"""
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["checks"]["db"], "ok")
        self.assertIn("uptime_s", body)
        self.assertIn("llm", body)
        for key in ("calls", "prompt_tokens", "completion_tokens", "failures"):
            self.assertIn(key, body["llm"])

    def test_health_has_kg_version_after_warm(self):
        """预热知识层后健康检查携带图谱版本。"""
        webapp._shared_knowledge()   # 直接预热全局图谱（无需 DeepSeek Key）
        r = self.client.get("/api/health")
        body = r.get_json()
        self.assertTrue(body["kg_version"])   # v1.20 等版本串


class ObservabilityTests(unittest.TestCase):
    def test_record_llm_accumulates(self):
        before = observability.usage_snapshot()
        observability.record_llm(SimpleNamespace(prompt_tokens=120, completion_tokens=35))
        observability.record_llm(SimpleNamespace(prompt_tokens=80, completion_tokens=0))
        snap = observability.usage_snapshot()
        self.assertEqual(snap["calls"], before["calls"] + 2)
        self.assertEqual(snap["prompt_tokens"], before["prompt_tokens"] + 200)
        self.assertEqual(snap["completion_tokens"], before["completion_tokens"] + 35)
        self.assertIsInstance(snap["uptime_s"], int)

    def test_record_llm_failure(self):
        before = observability.usage_snapshot()["failures"]
        observability.record_llm_failure()
        self.assertEqual(observability.usage_snapshot()["failures"], before + 1)

    def test_access_log_written(self):
        """请求后访问日志文件新增一行含 rid/method/status 的 JSON。"""
        log_file = observability.LOG_FILE
        existed = log_file.exists()
        size_before = log_file.stat().st_size if existed else 0
        c = webapp.app.test_client()
        c.get("/api/health")
        self.assertTrue(log_file.exists())
        tail = log_file.read_text(encoding="utf-8").splitlines()[-1]
        entry = json.loads(tail)
        self.assertIn("rid", entry)
        self.assertEqual(entry["path"], "/api/health")
        self.assertEqual(entry["status"], 200)
        self.assertIn("ms", entry)
        self.assertGreaterEqual(len(entry["rid"]), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
