# -*- coding: utf-8 -*-
"""引用溯源：回复必须能追溯到图谱节点或文档原文，标准依据与历史案例分开标记。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import webapp
from agent import DOC_LABELS, MaintAgent


class CitationCollectTests(unittest.TestCase):
    def setUp(self):
        self.agent = MaintAgent(api_key="test-key-only-for-client-init")

    def test_match_fault_cites_graph_node(self):
        self.agent._match_fault("VMC850 报 X03")
        cites = self.agent.citations
        self.assertEqual(len(cites), 1)
        cite = cites[0]
        self.assertEqual(cite["kind"], "graph")
        self.assertEqual(cite["label"], "故障图谱")
        self.assertIn("伺服电机过载", cite["title"])
        self.assertIn("现象", cite["excerpt"])

    def test_match_fault_without_hit_cites_nothing(self):
        self.agent._match_fault("打印机卡纸")
        self.assertEqual(self.agent.citations, [])

    def test_get_causes_cites_chain_summary(self):
        self.agent._get_causes("F_SERVO_OVERLOAD")
        cite = self.agent.citations[0]
        self.assertEqual(cite["kind"], "graph")
        self.assertIn("排查链", cite["title"])
        self.assertIn("由简到繁", cite["excerpt"])

    def test_search_docs_separates_manual_and_case_labels(self):
        self.agent._search_docs("506 润滑压力异常")
        cites = self.agent.citations
        self.assertTrue(cites)
        for cite in cites:
            self.assertEqual(cite["kind"], "doc")
            self.assertTrue(cite["label"])
            self.assertLessEqual(len(cite["excerpt"]), 220)
        labels = {c["label"] for c in cites}
        self.assertTrue(labels.issubset(set(DOC_LABELS.values())))

    def test_same_source_is_only_cited_once(self):
        self.agent._search_docs("506 润滑压力异常")
        count = len(self.agent.citations)
        self.agent._search_docs("506 润滑压力异常")
        self.assertEqual(len(self.agent.citations), count)

    def test_citation_list_is_capped(self):
        for i in range(12):
            self.agent._cite({"kind": "doc", "label": f"来源{i}", "excerpt": f"内容{i}"})
        self.assertEqual(len(self.agent.citations), 8)


REPLY = "师傅，506 是润滑压力异常，先看油箱液位。"


class FakeAgent:
    def __init__(self):
        self.trace = []
        self.citations = [
            {"kind": "doc", "label": "维修案例", "title": "repair_history.txt", "excerpt": "更换润滑泵单元，试机正常"},
            {"kind": "graph", "label": "故障图谱", "title": "VMC850 润滑系统压力异常", "excerpt": "现象：润滑压力建立不起来"},
        ]
        self.kg = SimpleNamespace(match_fault=lambda text: None)

    def chat(self, message):
        return REPLY


class CitationApiTests(unittest.TestCase):
    def setUp(self):
        self.client = webapp.app.test_client()
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "cite-test"

    def test_chat_returns_citations(self):
        with patch.object(webapp, "get_agent", return_value=FakeAgent()):
            data = self.client.post("/api/chat", json={"message": "506 报警"}).get_json()
        self.assertEqual(len(data["citations"]), 2)
        labels = [c["label"] for c in data["citations"]]
        self.assertEqual(labels, ["维修案例", "故障图谱"])
        self.assertTrue(all(c["excerpt"] for c in data["citations"]))

    def test_citations_do_not_invent_root_cause(self):
        """来源摘录必须来自工具返回的原文，不得夹带编造的结论。"""
        with patch.object(webapp, "get_agent", return_value=FakeAgent()):
            data = self.client.post("/api/chat", json={"message": "506 报警"}).get_json()
        for cite in data["citations"]:
            self.assertNotIn("建议直接更换主轴", cite["excerpt"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
