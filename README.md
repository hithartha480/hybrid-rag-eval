# hybrid-rag-eval

Self-correcting hybrid retrieval-augmented generation (RAG) pipeline with a 40-question ablation benchmark, FastAPI backend, minimal React UI, Docker setup, and GitHub Actions CI.

## Architecture

1. **Ingestion (`src/ingest.py`)** — Reads `.md`, `.txt`, and `.pdf` files from `data/raw/`, splits text into overlapping word chunks (`140` words, `35` overlap), writes `chunks.jsonl`, and builds a dense index (`BAAI/bge-small-en-v1.5` + FAISS `IndexFlatIP`, with an offline TF-IDF hash + NumPy fallback for CPU-only CI).
2. **Retrieval (`src/retriever.py`)** — Supports `dense`, `bm25` (`rank_bm25`), `hybrid` (Reciprocal Rank Fusion, `k=60`), and `hybrid_rerank` (`BAAI/bge-reranker-base` cross-encoder).
3. **Self-Correction Loop (`src/graph.py`)** — LangGraph state machine (`retrieve -> generate -> verify -> rewrite -> retrieve`) with bounded retries (`MAX_RETRIES=2`) when sentence-level claim grounding falls below `FAITHFULNESS_THRESHOLD=0.60`.
4. **Generation (`src/llm.py`)** — Pluggable backend: Google Gemini free-tier API (`GEMINI_API_KEY`), local Ollama (`OLLAMA_MODEL`), or deterministic extractive sentence selector for offline testing.
5. **Evaluation (`src/eval.py`)** — Benchmarks all four retrieval modes across 40 grounded questions in `data/eval_questions.json` (`exact_term`, `semantic`, `numeric`, and `multi_hop`). Reports `Recall@5`, `MRR@5`, keyword hit rate, faithfulness, average retries, and `p50`/`p95` latency.
6. **Serving & UI (`src/api.py`, `ui/`)** — FastAPI server (`/health`, `/retrieve`, `/query`, `/ingest`, `/metrics`) paired with a minimal React + Vite frontend displaying cited chunks, faithfulness score, retry count, and execution trace.

## Verified Benchmark Results (CPU, Neural Stack)

Questions: `40` | Chunks: `25` | Top-K: `5` | Tests: `6/6 passing` (`pytest`, `27.31s`)
Backends: `BAAI/bge-small-en-v1.5` (`faiss_ip`), `rank_bm25`, `BAAI/bge-reranker-base`, `langgraph`, extractive fallback

| Mode | Recall@5 | MRR@5 | Keyword Hit | Faithfulness | Avg Retries | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.988 | 0.968 | 0.963 | 1.000 | 0.00 | 15.14 | 18.59 |
| `bm25` | 0.988 | 0.983 | 0.979 | 1.000 | 0.00 | 1.97 | 2.13 |
| `hybrid` | 1.000 | 1.000 | 0.979 | 1.000 | 0.00 | 14.97 | 16.76 |
| `hybrid_rerank` | 1.000 | 0.971 | 0.992 | 1.000 | 0.00 | 3001.52 | 3424.71 |

## Trade-Offs and Limitations

- **`hybrid` vs. `hybrid_rerank`:** Hybrid RRF (`dense` + `bm25`) achieved `1.000` Recall@5 and `1.000` MRR@5 at `16.76 ms` p95 (slightly faster than dense-only at `18.59 ms`). Adding the `bge-reranker-base` cross-encoder on CPU improved keyword hit (`0.979 -> 0.992`) but increased p95 latency roughly `204x` (`3,424.71 ms`).
- **Generation and verification:** The benchmark above ran with the deterministic extractive generator, which quotes retrieved sentences directly (`faithfulness = 1.000`, `avg_retries = 0.00`). Setting `GEMINI_API_KEY` switches generation to Gemini to exercise real LLM synthesis and claim-verification retries.
- **Corpus size:** The included ML systems corpus contains 8 documents (25 chunks), so retrieval scores are near ceiling. Scaling to thousands of noisy documents will widen the gap between `bm25`, `dense`, `hybrid`, and `hybrid_rerank`.
- **Claim verifier:** Claim checking currently uses lexical token overlap (`>= 0.55`). Replacing it with an NLI model would better handle paraphrased claims at higher latency.

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m src.ingest
python -m src.eval
python -m pytest -v
uvicorn src.api:app --reload
