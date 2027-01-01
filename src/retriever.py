import json
import math
import time
from typing import Literal

import numpy as np

from src.config import (
    CANDIDATE_K,
    CHUNKS_PATH,
    DENSE_NPY_PATH,
    EMBED_MODEL,
    FAISS_PATH,
    INDEX_META_PATH,
    RERANK_MODEL,
    RRF_K,
    TOP_K,
)
from src.ingest import STOPWORDS, _hash_vec, tokenize

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class SimpleBM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(corpus_tokens))
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in corpus_tokens:
            counts: dict[str, int] = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        n = len(corpus_tokens)
        self.idf = {tok: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.corpus_tokens), dtype="float32")
        for idx, doc_tf in enumerate(self.tf):
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))
            score = 0.0
            for tok in query_tokens:
                freq = doc_tf.get(tok)
                if not freq:
                    continue
                score += self.idf.get(tok, 0.0) * (freq * (self.k1 + 1.0)) / (freq + norm)
            scores[idx] = score
        return scores


class HybridRetriever:
    def __init__(self, load_reranker: bool = True):
        if not CHUNKS_PATH.exists() or not INDEX_META_PATH.exists():
            raise FileNotFoundError("Processed index not found. Run: python -m src.ingest")

        with CHUNKS_PATH.open("r", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]
        self.meta = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
        self.embed_backend = self.meta.get("embed_backend", "tfidf_hash")
        self.idf = self.meta.get("idf", {})

        self.vectors = np.load(str(DENSE_NPY_PATH)).astype("float32")
        self.faiss_index = None
        if FAISS_PATH.exists():
            try:
                import faiss

                self.faiss_index = faiss.read_index(str(FAISS_PATH))
            except ImportError:
                self.faiss_index = None

        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        try:
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi(tokenized_corpus)
            self.bm25_backend = "rank_bm25"
        except ImportError:
            self.bm25 = SimpleBM25(tokenized_corpus)
            self.bm25_backend = "simple_bm25"

        self.embedder = None
        if self.embed_backend == "bge":
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(EMBED_MODEL)

        self.reranker = None
        self.rerank_backend = "lexical_cross"
        if load_reranker:
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(RERANK_MODEL)
                self.rerank_backend = "bge_reranker"
            except ImportError:
                self.reranker = None
                self.rerank_backend = "lexical_cross"

    def _encode_query(self, query: str) -> np.ndarray:
        if self.embedder is not None:
            vec = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vec, dtype="float32")[0]
        return _hash_vec(query, idf=self.idf)

    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_vec = self._encode_query(query)
        limit = min(k, len(self.chunks))
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q_vec.reshape(1, -1), limit)
            return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
        sims = self.vectors @ q_vec
        top_idx = np.argsort(sims)[::-1][:limit]
        return [(int(i), float(sims[i])) for i in top_idx]

    def _bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float32")
        top_idx = np.argsort(scores)[::-1][: min(k, len(self.chunks))]
        return [(int(i), float(scores[i])) for i in top_idx]

    @staticmethod
    def _rrf_fuse(lists: list[list[tuple[int, float]]], rrf_k: int = RRF_K) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranked in lists:
            for rank, (doc_idx, _) in enumerate(ranked, start=1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def _lexical_rerank_score(self, query: str, text: str, rrf_score: float) -> float:
        q_terms = [t for t in tokenize(query) if t not in STOPWORDS]
        if not q_terms:
            return rrf_score
        t_low = text.lower()
        doc_terms = set(tokenize(text))
        coverage = sum(1 for t in q_terms if t in doc_terms) / len(q_terms)
        bigrams = [f"{q_terms[i]} {q_terms[i + 1]}" for i in range(len(q_terms) - 1)]
        bigram_hits = sum(1 for bg in bigrams if bg in t_low) / max(1, len(bigrams))
        numeric_terms = [t for t in q_terms if any(ch.isdigit() for ch in t)]
        numeric_hits = (
            sum(1 for t in numeric_terms if t in doc_terms) / len(numeric_terms)
            if numeric_terms
            else 0.0
        )
        return 0.55 * coverage + 0.20 * bigram_hits + 0.15 * numeric_hits + 10.0 * rrf_score

    def retrieve(self, query: str, top_k: int = TOP_K, mode: Mode = "hybrid_rerank") -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        if mode == "dense":
            ranked = self._dense_search(query, top_k)
        elif mode == "bm25":
            ranked = self._bm25_search(query, top_k)
        else:
            dense = self._dense_search(query, CANDIDATE_K)
            sparse = self._bm25_search(query, CANDIDATE_K)
            ranked = self._rrf_fuse([dense, sparse])[:CANDIDATE_K]

        if mode == "hybrid_rerank":
            if self.reranker is not None:
                pairs = [(query, self.chunks[idx]["text"]) for idx, _ in ranked]
                ce_scores = self.reranker.predict(pairs)
                ranked = sorted(
                    [(idx, float(score)) for (idx, _), score in zip(ranked, ce_scores)],
                    key=lambda x: x[1],
                    reverse=True,
                )[:top_k]
            else:
                ranked = sorted(
                    [
                        (idx, self._lexical_rerank_score(query, self.chunks[idx]["text"], rrf_score))
                        for idx, rrf_score in ranked
                    ],
                    key=lambda x: x[1],
                    reverse=True,
                )[:top_k]
        else:
            ranked = ranked[:top_k]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        results = [{**self.chunks[idx], "score": round(score, 6)} for idx, score in ranked]
        return results, latency_ms
