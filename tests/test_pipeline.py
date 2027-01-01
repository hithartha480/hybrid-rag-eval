import unittest

from fastapi.testclient import TestClient

from src.api import app
from src.eval import mrr_at_k, recall_at_k
from src.graph import SelfCorrectingRAG, rewrite_query, verify_claims
from src.ingest import chunk_words
from src.retriever import HybridRetriever


class TestHybridRAGPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = HybridRetriever(load_reranker=True)
        cls.rag = SelfCorrectingRAG(cls.retriever)

    def test_chunk_words_overlap(self):
        text = " ".join(f"w{i}" for i in range(100))
        chunks = chunk_words(text, size=40, overlap=10)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[0].endswith("w39"))
        self.assertTrue(chunks[1].startswith("w30"))

    def test_all_retrieval_modes(self):
        query = "What smoothing constant k is used in Reciprocal Rank Fusion?"
        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            results, ms = self.retriever.retrieve(query, top_k=5, mode=mode)
            self.assertEqual(len(results), 5)
            self.assertGreaterEqual(ms, 0.0)
            self.assertEqual(recall_at_k(results, ["hybrid_retrieval.md"]), 1.0)
            self.assertGreater(mrr_at_k(results, ["hybrid_retrieval.md"]), 0.0)

    def test_verify_claims_flags_unsupported(self):
        chunks = [{"id": "a_0", "source": "a.md", "text": "PagedAttention splits KV cache into fixed-size logical blocks."}]
        supported_score, unsupported = verify_claims(
            "PagedAttention splits KV cache into fixed-size logical blocks. Mars rover uses nuclear batteries.",
            chunks,
        )
        self.assertLess(supported_score, 1.0)
        self.assertEqual(len(unsupported), 1)

    def test_rewrite_query_adds_terms(self):
        rewritten = rewrite_query("Explain PagedAttention", ["Memory fragmentation wastes capacity."], 0)
        self.assertIn("Explain PagedAttention", rewritten)
        self.assertGreater(len(rewritten.split()), 2)

    def test_self_correcting_rag_trace(self):
        result = self.rag.run("How does FedProx combat client drift?", mode="hybrid_rerank", top_k=5)
        self.assertIn("answer", result)
        self.assertIn("faithfulness", result)
        self.assertGreaterEqual(result["faithfulness"], 0.6)
        self.assertGreaterEqual(len(result["trace"]), 3)

    def test_api_endpoints(self):
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["index_loaded"])

            resp = client.post(
                "/query",
                json={"question": "What is q_max for signed INT4 quantization?", "mode": "hybrid_rerank", "top_k": 3},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(len(body["chunks"]), 3)
            self.assertIn("faithfulness", body)

            metrics = client.get("/metrics")
            self.assertEqual(metrics.status_code, 200)
            self.assertEqual(metrics.json()["question_count"], 40)


if __name__ == "__main__":
    unittest.main()
