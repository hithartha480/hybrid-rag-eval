import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import BENCHMARKS_DIR, TOP_K
from src.graph import SelfCorrectingRAG
from src.ingest import build_index
from src.retriever import HybridRetriever, Mode

state: dict = {"retriever": None, "rag": None}


def _load_pipeline() -> None:
    retriever = HybridRetriever(load_reranker=True)
    state["retriever"] = retriever
    state["rag"] = SelfCorrectingRAG(retriever)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _load_pipeline()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(title="hybrid-rag-eval", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2)
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=TOP_K, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    retriever = state["retriever"]
    return {
        "status": "ok",
        "index_loaded": retriever is not None,
        "chunk_count": len(retriever.chunks) if retriever else 0,
        "backends": {
            "embed": retriever.embed_backend if retriever else None,
            "bm25": retriever.bm25_backend if retriever else None,
            "rerank": retriever.rerank_backend if retriever else None,
        },
    }


@app.post("/retrieve")
def retrieve(req: QueryRequest) -> dict:
    retriever: HybridRetriever | None = state["retriever"]
    if retriever is None:
        raise HTTPException(status_code=503, detail="Index not loaded. Call POST /ingest first.")
    chunks, latency_ms = retriever.retrieve(req.question, top_k=req.top_k, mode=req.mode)
    return {
        "question": req.question,
        "mode": req.mode,
        "latency_ms": round(latency_ms, 2),
        "chunks": chunks,
    }


@app.post("/query")
def query(req: QueryRequest) -> dict:
    rag: SelfCorrectingRAG | None = state["rag"]
    if rag is None:
        raise HTTPException(status_code=503, detail="Index not loaded. Call POST /ingest first.")
    return rag.run(req.question, mode=req.mode, top_k=req.top_k)


@app.post("/ingest")
def ingest() -> dict:
    meta = build_index()
    _load_pipeline()
    return {k: v for k, v in meta.items() if k != "idf"}


@app.get("/metrics")
def metrics() -> dict:
    results_path = BENCHMARKS_DIR / "results.json"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not found. Run: python -m src.eval")
    return json.loads(results_path.read_text(encoding="utf-8"))
