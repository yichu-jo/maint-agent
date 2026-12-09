# -*- coding: utf-8 -*-
"""阶段二 RAG 混合检索与 80 题消融评测专项测试（纯离线 Mock，零 API 成本）。"""
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

import benchmark_rag_ablation as ablation  # noqa: E402
from rag.retriever import (  # noqa: E402
    CORPUS_DIR,
    ApiReranker,
    BM25Retriever,
    CharNgramDenseEmbedder,
    HybridRetriever,
    LexicalCrossReranker,
    OpenAIEmbedder,
    VectorRetriever,
)
import webapp  # noqa: E402


class Bm25AblationSwitchTests(unittest.TestCase):
    def test_intent_routing_switch_affects_history_ranking(self):
        q = "主轴过热滤网堵塞那次怎么解决的"
        no_intent = BM25Retriever(use_title_boost=True, use_intent_routing=False, use_synonyms=False)
        with_intent = BM25Retriever(use_title_boost=True, use_intent_routing=True, use_synonyms=True)
        h_off = no_intent.search(q, top_k=3)
        h_on = with_intent.search(q, top_k=3)
        self.assertNotEqual(h_off[0]["doc"], "repair_history.txt")
        self.assertEqual(h_on[0]["doc"], "repair_history.txt")

    def test_synonym_expansion_switch(self):
        r_off = BM25Retriever(use_synonyms=False)
        r_on = BM25Retriever(use_synonyms=True)
        q = "孔径越加工越大走偏了怎么回事"
        self.assertTrue(r_on.search(q, top_k=3))
        self.assertGreaterEqual(len(r_off.chunks), 10)


class VectorAndCacheTests(unittest.TestCase):
    def test_char_ngram_dense_embedder_normalized_and_semantic(self):
        emb = CharNgramDenseEmbedder(dim=2048)
        v_a, v_b, v_c = emb.embed([
            "主轴过热冷却水箱滤网堵塞",
            "主轴温度偏高冷却散热异常滤网堵了",
            "明天上午九点车间开班前会",
        ])
        norm_a = math.sqrt(sum(x * x for x in v_a))
        self.assertAlmostEqual(norm_a, 1.0, places=5)
        sim_ab = sum(x * y for x, y in zip(v_a, v_b))
        sim_ac = sum(x * y for x, y in zip(v_a, v_c))
        self.assertGreater(sim_ab, sim_ac)

    def test_vector_retriever_search_and_add_document(self):
        emb = CharNgramDenseEmbedder(dim=512)
        vr = VectorRetriever(embedder=emb)
        hits = vr.search("伺服电机过载 431 报警", top_k=3)
        self.assertTrue(hits)
        n = vr.add_document(
            "reflow_cases.txt",
            "【回流案例·VMC850·特种气缸渗油】\n设备：VMC850；确认根因：氟橡胶密封圈老化，需更换密封圈。",
        )
        self.assertEqual(n, 1)
        hits2 = vr.search("氟橡胶密封圈老化", top_k=3)
        self.assertEqual(hits2[0]["doc"], "reflow_cases.txt")

    def test_openai_embedder_disk_cache_avoids_duplicate_api_calls(self):
        calls = {"n": 0}

        class FakeEmbClient:
            def __init__(self):
                self.embeddings = SimpleNamespace(create=self._create)

            def _create(self, model, input):
                calls["n"] += 1
                data = []
                for idx, txt in enumerate(input):
                    val = float(len(txt) + idx + 1)
                    data.append(SimpleNamespace(index=idx, embedding=[val, 1.0, 0.5, 0.25]))
                return SimpleNamespace(data=data)

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "emb_cache.json"
            emb = OpenAIEmbedder(
                api_key="sk-test", model="fake-bge", cache_path=cache_file, client=FakeEmbClient()
            )
            vecs1 = emb.embed(["431 伺服过载", "506 润滑异常"])
            self.assertEqual(calls["n"], 1)
            self.assertTrue(cache_file.exists())
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in vecs1[0])), 1.0, places=5)

            # 同实例二次查询命中内存缓存
            vecs2 = emb.embed(["431 伺服过载"])
            self.assertEqual(calls["n"], 1)
            self.assertEqual(vecs1[0], vecs2[0])

            # 新实例从磁盘缓存恢复，同样零 API 调用
            emb2 = OpenAIEmbedder(
                api_key="sk-test", model="fake-bge", cache_path=cache_file, client=FakeEmbClient()
            )
            vecs3 = emb2.embed(["506 润滑异常"])
            self.assertEqual(calls["n"], 1)
            self.assertEqual(vecs1[1], vecs3[0])


class HybridRrfTests(unittest.TestCase):
    def test_rrf_fusion_promotes_consensus_and_deduplicates(self):
        fake_bm25 = SimpleNamespace(
            chunks=[{"doc": "a.txt"}, {"doc": "b.txt"}, {"doc": "c.txt"}],
            search=lambda q, top_k=12: [
                {"doc": "a.txt", "text": "only bm25 top", "score": 9.0},
                {"doc": "b.txt", "text": "consensus chunk", "score": 8.0},
            ],
        )
        fake_vec = SimpleNamespace(
            embedder=SimpleNamespace(name="fake-vec"),
            search=lambda q, top_k=12: [
                {"doc": "c.txt", "text": "only vec top", "score": 0.9},
                {"doc": "b.txt", "text": "consensus chunk", "score": 0.85},
            ],
        )
        hr = HybridRetriever(bm25=fake_bm25, vector=fake_vec, rrf_k=60, bm25_weight=1.0, vector_weight=1.0)
        hits = hr.search("test", top_k=3)
        self.assertEqual(hits[0]["doc"], "b.txt")
        self.assertEqual(sorted(hits[0]["sources"]), ["bm25", "vector"])
        self.assertEqual(len({(h["doc"], h["text"]) for h in hits}), len(hits))

    def test_vector_failure_degrades_gracefully_to_bm25(self):
        bm25 = BM25Retriever()

        class BrokenVec:
            embedder = SimpleNamespace(name="broken-vec")

            def search(self, query, top_k=12):
                raise ConnectionError("embedding api unreachable")

        hr = HybridRetriever(bm25=bm25, vector=BrokenVec())
        dbg = hr.search_with_debug("431 报警是什么原因", top_k=3)
        self.assertEqual(dbg["mode"], "hybrid-degraded")
        self.assertTrue(dbg["hits"])
        self.assertEqual(dbg["hits"][0]["doc"], "manual_alarm_codes.txt")
        self.assertEqual(dbg["vector_hits"], [])

    def test_from_env_switches_modes(self):
        with patch.dict(os.environ, {"EMBEDDING_API_KEY": "", "MAINT_RAG_MODE": ""}, clear=False):
            hr_default = HybridRetriever.from_env()
            self.assertEqual(hr_default.status()["mode"], "bm25-only")
        with patch.dict(os.environ, {"EMBEDDING_API_KEY": "", "MAINT_RAG_MODE": "hybrid_local"}, clear=False):
            hr_local = HybridRetriever.from_env()
            self.assertEqual(hr_local.status()["mode"], "hybrid")
            self.assertEqual(hr_local.status()["embedder"], "local-subword-dense-2048")
            self.assertEqual(hr_local.status()["reranker"], "cross-feature-v1")


class RerankerTests(unittest.TestCase):
    def test_lexical_cross_reranker_promotes_exact_code_and_section_title(self):
        reranker = LexicalCrossReranker()
        cands = [
            {"doc": "manual_alarm_codes.txt", "text": "【通用安全】断电注意安全，报了故障先看总开关。", "score": 0.025, "bm25_score": 4.0, "vec_score": 0.5, "sources": ["bm25", "vector"]},
            {"doc": "manual_alarm_codes.txt", "text": "【431 伺服过载报警】\n现象：报 431 报警，伺服电机过载不转。\n步骤：先查接线端子。", "score": 0.018, "bm25_score": 11.0, "vec_score": 0.0, "sources": ["bm25"]},
        ]
        out = reranker.rerank("431 伺服过载报警怎么查", cands, top_k=2)
        self.assertEqual(len(out), 2)
        self.assertIn("431 伺服过载报警", out[0]["text"])
        self.assertIn("coarse_score", out[0])

    def test_api_reranker_parses_results_and_falls_back_on_error(self):
        cands = [
            {"doc": "a.txt", "text": "无关段落，随便写点内容。", "score": 0.02, "bm25_score": 1.0, "vec_score": 0.1, "sources": ["bm25"]},
            {"doc": "b.txt", "text": "【506 润滑压力异常】润滑油液位过低会导致 506 报警。", "score": 0.019, "bm25_score": 9.0, "vec_score": 0.2, "sources": ["bm25"]},
        ]

        class FakeResp:
            def __init__(self, payload: bytes):
                self._payload = payload

            def read(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        rr = ApiReranker(api_key="rerank-test", model="BAAI/bge-reranker-v2-m3")
        ok_body = b'{"results":[{"index":1,"relevance_score":0.94},{"index":0,"relevance_score":0.12}]}'
        with patch("rag.retriever.urllib.request.urlopen", return_value=FakeResp(ok_body)):
            ranked = rr.rerank("506 润滑异常", cands, top_k=2)
        self.assertEqual(ranked[0]["doc"], "b.txt")
        self.assertAlmostEqual(ranked[0]["score"], 0.94, places=3)
        self.assertFalse(rr._degraded)

        # 网络超时时平滑降级为 LexicalCrossReranker，不阻断检索链路
        with patch("rag.retriever.urllib.request.urlopen", side_effect=OSError("network down")):
            degraded = rr.rerank("506 润滑异常", cands, top_k=2)
        self.assertTrue(rr._degraded)
        self.assertEqual(degraded[0]["doc"], "b.txt")


class RagApiTests(unittest.TestCase):
    def setUp(self):
        webapp._KG = None
        webapp._RETRIEVER = None
        self.client = webapp.app.test_client()

    def tearDown(self):
        webapp._KG = None
        webapp._RETRIEVER = None

    def test_health_exposes_rag_status(self):
        webapp._shared_knowledge()
        body = self.client.get("/api/health").get_json()
        self.assertIsNotNone(body["rag"])
        self.assertIn(body["rag"]["mode"], ("bm25-only", "hybrid"))
        self.assertGreater(body["rag"]["chunks"], 10)

    def test_rag_search_endpoint_auth_and_debug_payload(self):
        self.assertEqual(self.client.post("/api/rag/search", json={"query": "431"}).status_code, 302)
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "rag-api-test"
        bad = self.client.post("/api/rag/search", json={"query": "  "})
        self.assertEqual(bad.status_code, 400)
        ok = self.client.post("/api/rag/search", json={"query": "431 伺服过载", "top_k": 3})
        self.assertEqual(ok.status_code, 200)
        body = ok.get_json()
        self.assertIn("hits", body)
        self.assertIn("bm25_hits", body)
        self.assertIn("vector_hits", body)
        self.assertTrue(body["hits"])


class AblationSuiteSanityTests(unittest.TestCase):
    def test_all_80_cases_and_anchors_valid(self):
        self.assertGreaterEqual(len(ablation.ALL_CASES), 80)
        corpus_texts = {p.name: p.read_text(encoding="utf-8") for p in CORPUS_DIR.glob("*.txt")}
        for query, expected_doc, anchor, tier, note in ablation.ALL_CASES:
            docs = expected_doc if isinstance(expected_doc, tuple) else (expected_doc,)
            self.assertTrue(
                any(anchor in corpus_texts[d] for d in docs),
                f"Anchor '{anchor}' missing in {docs} for query '{query}'",
            )

    def test_ablation_shows_3layer_and_hybrid_beat_raw_bm25(self):
        report = ablation.run_ablation(online=False)
        by_cfg = {r["config"]: r for r in report["results"]}
        self.assertGreater(by_cfg["bm25_3layer"]["all"]["recall_at_1"], by_cfg["raw_bm25"]["all"]["recall_at_1"])
        self.assertGreater(by_cfg["bm25_3layer"]["all"]["mrr_at_3"], by_cfg["raw_bm25"]["all"]["mrr_at_3"])
        self.assertGreater(by_cfg["hybrid_rrf"]["all"]["recall_at_1"], by_cfg["raw_bm25"]["all"]["recall_at_1"])
        self.assertGreater(by_cfg["hybrid_rrf"]["all"]["mrr_at_3"], by_cfg["raw_bm25"]["all"]["mrr_at_3"])
        self.assertIn("hybrid_rerank", by_cfg)
        self.assertGreater(by_cfg["hybrid_rerank"]["all"]["recall_at_1"], by_cfg["hybrid_rrf"]["all"]["recall_at_1"])
        self.assertGreater(by_cfg["hybrid_rerank"]["hard"]["recall_at_1"], by_cfg["bm25_3layer"]["hard"]["recall_at_1"])
        self.assertGreater(by_cfg["hybrid_rerank"]["hard"]["mrr_at_3"], by_cfg["bm25_3layer"]["hard"]["mrr_at_3"])
        self.assertEqual(by_cfg["hybrid_rerank"]["all"]["anchor_at_3"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
