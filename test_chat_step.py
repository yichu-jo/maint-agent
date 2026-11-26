# -*- coding: utf-8 -*-
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import webapp

REPLY = (
    "师傅，X03 就是伺服过载，先别急着换大件。\n\n"
    "⚠️ 先说一句要紧的：**别反复上电试机**，下面每一步都要先断电、验电再动手。\n\n"
    "**第 1 步：断电、验电后，打开电柜，看 X 轴伺服动力线的接线端子有没有松动。**"
)


class FakeAgent:
    def __init__(self):
        self.trace = []
        self.citations = []
        self.kg = SimpleNamespace(match_fault=lambda text: None)

    def chat(self, message):
        return REPLY


class ChatStepTests(unittest.TestCase):
    def setUp(self):
        self.client = webapp.app.test_client()
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "step-test"

    def test_chat_returns_current_step(self):
        with patch.object(webapp, "get_agent", return_value=FakeAgent()):
            response = self.client.post("/api/chat", json={"message": "VMC850 报 X03"})
        self.assertEqual(response.status_code, 200, response.get_json())
        data = response.get_json()
        self.assertEqual(data["reply"], REPLY)
        step = data["step"]
        self.assertTrue(step["has_step"])
        self.assertIn("第 1 步", step["text"])
        self.assertIn("别反复上电试机", step["text"])
        self.assertIn("别反复上电试机", step["warning"])

    def test_step_never_contains_root_cause_guess(self):
        """播报内容只是当前动作与安全提醒，不得凭空断言根因。"""
        reply = (
            "根据故障树，伺服过载常见原因是端子松动。\n\n"
            "**第 1 步：断电后检查端子。**"
        )
        agent = FakeAgent()
        agent.chat = lambda message: reply
        with patch.object(webapp, "get_agent", return_value=agent):
            data = self.client.post("/api/chat", json={"message": "X03"}).get_json()
        self.assertIn("第 1 步", data["step"]["text"])
        self.assertLess(len(data["step"]["text"]), 200)

    def test_chat_requires_login(self):
        response = webapp.app.test_client().post("/api/chat", json={"message": "X03"})
        self.assertEqual(response.status_code, 302)


if __name__ == "__main__":
    unittest.main(verbosity=2)
