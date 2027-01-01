import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
FAISS_PATH = PROCESSED_DIR / "faiss.index"
DENSE_NPY_PATH = PROCESSED_DIR / "dense_vectors.npy"
INDEX_META_PATH = PROCESSED_DIR / "index_meta.json"
EVAL_PATH = ROOT_DIR / "data" / "eval_questions.json"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "auto")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "140"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "35"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "16"))
TOP_K = int(os.getenv("TOP_K", "5"))
RRF_K = int(os.getenv("RRF_K", "60"))
FAITHFULNESS_THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.60"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
HASH_DIM = 384
