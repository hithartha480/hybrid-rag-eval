import re
import time
from typing import TypedDict

from src.config import FAITHFULNESS_THRESHOLD, MAX_RETRIES, TOP_K
from src.ingest import STOPWORDS, tokenize
from src.llm import generate_answer
from src.retriever import HybridRetriever, Mode


class RAGState(TypedDict, total=False):
    query: str
    active_query: str
    mode: Mode
    top_k: int
    chunks: list[dict]
    answer: str
    llm_backend: str
    faithfulness: float
    unsupported_claims: list[str]
    retry_count: int
    trace: list[dict]
    retrieve_ms: float
    generate_ms: float
    verify_ms: float
    total_ms: float


def _extract_claims(answer: str) -> list[str]:
    cleaned = re.sub(r"\[[^\]]+\]", "", answer)
    parts = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 15]


def verify_claims(answer: str, chunks: list[dict]) -> tuple[float, list[str]]:
    claims = _extract_claims(answer)
    if not claims:
        return 0.0, []
    context_tokens = set()
    for chunk in chunks:
        context_tokens.update(t for t in tokenize(chunk["text"]) if t not in STOPWORDS)
    if not context_tokens:
        return 0.0, claims

    supported = 0
    unsupported: list[str] = []
    for claim in claims:
        c_tokens = [t for t in tokenize(claim) if t not in STOPWORDS]
        if not c_tokens:
            supported += 1
            continue
        overlap = sum(1 for t in c_tokens if t in context_tokens) / len(c_tokens)
        if overlap >= 0.55:
            supported += 1
        else:
            unsupported.append(claim)
    return round(supported / len(claims), 4), unsupported


def rewrite_query(original_query: str, unsupported_claims: list[str], retry_count: int) -> str:
    extra: list[str] = []
    for claim in unsupported_claims:
        for tok in tokenize(claim):
            if tok not in STOPWORDS and tok not in extra and len(tok) > 3:
                extra.append(tok)
            if len(extra) >= 5:
                break
    if extra:
        return f"{original_query} {' '.join(extra)}"
    if retry_count == 0:
        return f"{original_query} definition mechanism"
    return f"{original_query} architecture metrics"


class SelfCorrectingRAG:
    def __init__(self, retriever: HybridRetriever, max_retries: int = MAX_RETRIES, threshold: float = FAITHFULNESS_THRESHOLD):
        self.retriever = retriever
        self.max_retries = max_retries
        self.threshold = threshold
        self._compiled = self._build_langgraph()

    def _retrieve_node(self, state: RAGState) -> RAGState:
        chunks, ms = self.retriever.retrieve(
            state["active_query"],
            top_k=state.get("top_k", TOP_K),
            mode=state.get("mode", "hybrid_rerank"),
        )
        trace = list(state.get("trace", []))
        trace.append({"step": "retrieve", "query": state["active_query"], "hits": len(chunks), "ms": round(ms, 2)})
        return {
            **state,
            "chunks": chunks,
            "retrieve_ms": state.get("retrieve_ms", 0.0) + ms,
            "trace": trace,
        }

    def _generate_node(self, state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        answer, backend = generate_answer(state["query"], state.get("chunks", []))
        ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append({"step": "generate", "backend": backend, "ms": round(ms, 2)})
        return {
            **state,
            "answer": answer,
            "llm_backend": backend,
            "generate_ms": state.get("generate_ms", 0.0) + ms,
            "trace": trace,
        }

    def _verify_node(self, state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        score, unsupported = verify_claims(state.get("answer", ""), state.get("chunks", []))
        ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append({"step": "verify", "faithfulness": score, "unsupported": len(unsupported), "ms": round(ms, 2)})
        return {
            **state,
            "faithfulness": score,
            "unsupported_claims": unsupported,
            "verify_ms": state.get("verify_ms", 0.0) + ms,
            "trace": trace,
        }

    def _rewrite_node(self, state: RAGState) -> RAGState:
        retries = state.get("retry_count", 0)
        new_query = rewrite_query(state["query"], state.get("unsupported_claims", []), retries)
        trace = list(state.get("trace", []))
        trace.append({"step": "rewrite", "retry": retries + 1, "new_query": new_query})
        return {
            **state,
            "active_query": new_query,
            "retry_count": retries + 1,
            "trace": trace,
        }

    def _should_retry(self, state: RAGState) -> str:
        if state.get("faithfulness", 0.0) < self.threshold and state.get("retry_count", 0) < self.max_retries:
            return "rewrite"
        return "end"

    def _build_langgraph(self):
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(RAGState)
            graph.add_node("retrieve", self._retrieve_node)
            graph.add_node("generate", self._generate_node)
            graph.add_node("verify", self._verify_node)
            graph.add_node("rewrite", self._rewrite_node)
            graph.set_entry_point("retrieve")
            graph.add_edge("retrieve", "generate")
            graph.add_edge("generate", "verify")
            graph.add_conditional_edges("verify", self._should_retry, {"rewrite": "rewrite", "end": END})
            graph.add_edge("rewrite", "retrieve")
            return graph.compile()
        except ImportError:
            return None

    def run(self, query: str, mode: Mode = "hybrid_rerank", top_k: int = TOP_K) -> RAGState:
        t0 = time.perf_counter()
        initial: RAGState = {
            "query": query,
            "active_query": query,
            "mode": mode,
            "top_k": top_k,
            "retry_count": 0,
            "trace": [],
            "retrieve_ms": 0.0,
            "generate_ms": 0.0,
            "verify_ms": 0.0,
        }
        if self._compiled is not None:
            result = self._compiled.invoke(initial)
        else:
            state = initial
            while True:
                state = self._retrieve_node(state)
                state = self._generate_node(state)
                state = self._verify_node(state)
                if self._should_retry(state) == "rewrite":
                    state = self._rewrite_node(state)
                else:
                    break
            result = state
        result["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        result["retrieve_ms"] = round(result.get("retrieve_ms", 0.0), 2)
        result["generate_ms"] = round(result.get("generate_ms", 0.0), 2)
        result["verify_ms"] = round(result.get("verify_ms", 0.0), 2)
        return result
