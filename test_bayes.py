# -*- coding: utf-8 -*-
"""贝叶斯排查策略自学习测试：先验映射 / 后验更新 / 排序演化 / 安全门控 / 复位。

用内存副本测试，不落盘、不污染真实图谱。
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kg import graph
from kg.graph import FaultTree

KG_PATH = Path(__file__).parent / "kg" / "fault_tree.json"
FAULT = "F_SERVO_OVERLOAD"


class BayesLearningTests(unittest.TestCase):
    def setUp(self):
        self.kg = FaultTree()
        self.kg.reset_stats()

    def test_untrained_posterior_equals_prior(self):
        """无任何观测时，后验应等于人工先验（不发生偏移）。"""
        for c in self.kg.ranked_causes(FAULT):
            self.assertAlmostEqual(c["prob"], c["prior"], places=3, msg=c["name"])
            self.assertFalse(c["learned"])

    def test_prior_order_baseline(self):
        """基线排序：成本低档在前，档内先验降序。"""
        names = [c["name"] for c in self.kg.ranked_causes(FAULT)]
        self.assertIn("线路松动", names[0])          # 低成本 + 先验 0.40
        costs = [c["cost"] for c in self.kg.ranked_causes(FAULT)]
        order = {"低": 0, "中": 1, "高": 2}
        self.assertEqual(costs, sorted(costs, key=lambda c: order[c]))

    def test_hit_raises_posterior(self):
        """一次命中：命中项后验上升，同故障其余项后验下降。"""
        before = {c["id"]: c["prob"] for c in self.kg.ranked_causes(FAULT)}
        self.assertTrue(self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", "R-TEST-1"))
        after = {c["id"]: c["prob"] for c in self.kg.ranked_causes(FAULT)}
        self.assertGreater(after["C_PARAM_DRIFT"], before["C_PARAM_DRIFT"])
        self.assertLess(after["C_LOOSE_WIRING"], before["C_LOOSE_WIRING"])

    def test_repeated_hits_promote_rank(self):
        """重复确认真实根因后，该诱因在成本档内排名上升（贝叶斯自学习核心）。"""
        r0 = next(c["rank"] for c in self.kg.ranked_causes(FAULT) if c["id"] == "C_PARAM_DRIFT")
        for i in range(5):
            self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", f"R-TEST-{i}")
        causes = self.kg.ranked_causes(FAULT)
        row = next(c for c in causes if c["id"] == "C_PARAM_DRIFT")
        self.assertLess(row["rank"], r0)                      # 名次前进
        self.assertTrue(row["learned"])
        self.assertEqual(row["hits"], 5.0)
        # 低档内应升到第一（超过线路松动的 0.40 先验）
        low = [c for c in causes if c["cost"] == "低"]
        self.assertEqual(low[0]["id"], "C_PARAM_DRIFT")

    def test_cost_gate_never_violated(self):
        """安全铁律：无论后验多高，高成本诱因不得排到低成本诱因之前。"""
        for _ in range(30):
            self.kg.observe_outcome(FAULT, "C_DRIVER_FAIL", "R-TEST-X")   # 高成本项狂命中
        costs = [c["cost"] for c in self.kg.ranked_causes(FAULT)]
        order = {"低": 0, "中": 1, "高": 2}
        self.assertEqual(costs, sorted(costs, key=lambda c: order[c]))
        high = [c for c in self.kg.ranked_causes(FAULT) if c["cost"] == "高"]
        self.assertEqual(high[0]["id"], "C_DRIVER_FAIL")              # 仍是高档内第一

    def test_one_vs_rest_miss_weight(self):
        """未命中项的失败计数为 MISS_WEIGHT，命中项成功计数为 1。"""
        self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", "R-TEST-2")
        causes = {c["id"]: c for c in self.kg.ranked_causes(FAULT)}
        self.assertEqual(causes["C_PARAM_DRIFT"]["hits"], 1.0)
        self.assertEqual(causes["C_PARAM_DRIFT"]["misses"], 0.0)
        self.assertEqual(causes["C_LOOSE_WIRING"]["misses"], graph.MISS_WEIGHT)

    def test_small_sample_stability(self):
        """小样本不失控：单次观测后后验变动幅度受先验强度约束。"""
        before = next(c["prob"] for c in self.kg.ranked_causes(FAULT) if c["id"] == "C_PARAM_DRIFT")
        self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", "R-TEST-3")
        after = next(c["prob"] for c in self.kg.ranked_causes(FAULT) if c["id"] == "C_PARAM_DRIFT")
        self.assertLess(after - before, 0.25)   # 不会出现一次观测就跳到极值

    def test_ranking_delta_reports_movement(self):
        for i in range(5):
            self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", f"R-TEST-D{i}")
        rows = self.kg.ranking_delta(FAULT)
        row = next(r for r in rows if r["id"] == "C_PARAM_DRIFT")
        self.assertGreater(row["delta"], 0)
        self.assertLess(row["rank_now"], row["rank_prior"])

    def test_reset_clears_stats(self):
        self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", "R-TEST-4")
        self.assertGreater(self.kg.reset_stats(), 0)
        for c in self.kg.ranked_causes(FAULT):
            self.assertFalse(c["learned"])
            self.assertAlmostEqual(c["prob"], c["prior"], places=3)

    def test_unknown_ids_ignored(self):
        self.assertFalse(self.kg.observe_outcome("F_NOT_EXIST", "C_PARAM_DRIFT"))
        self.assertFalse(self.kg.observe_outcome(FAULT, "C_NOT_EXIST"))

    def test_stats_persist_roundtrip(self):
        """统计随图谱保存后可复现（临时文件，不覆盖真实图谱）。"""
        self.kg.observe_outcome(FAULT, "C_PARAM_DRIFT", "R-TEST-5")
        tmp = Path(__file__).parent / "_tmp_kg_bayes.json"
        try:
            self.kg.save(tmp)
            loaded = FaultTree(tmp)
            row = next(c for c in loaded.ranked_causes(FAULT) if c["id"] == "C_PARAM_DRIFT")
            self.assertEqual(row["hits"], 1.0)
            self.assertTrue(row["learned"])
        finally:
            if tmp.exists():
                tmp.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
