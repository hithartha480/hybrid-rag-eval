# hybrid-rag-eval

Self-correcting hybrid retrieval-augmented generation (RAG) pipeline with a 40-question ablation benchmark, FastAPI backend, minimal React UI, Docker setup, and GitHub Actions CI.

## Architecture

1. **Ingestion (`src/ingest.py`)** — Reads `.md`, `.txt`, and `.pdf` files from `data/raw/`, splits text into overlapping word chunks (`140` words, `35` overlap), writes `chunks.jsonl`, and builds a dense index (`BAAI/bge-small-en-v1.5` + FAISS `IndexFlatIP`, or deterministic 384-dim signed TF-IDF hash + NumPy fallback offline).
2. **Retrieval (`src/retriever.py`)** — Supports `dense`, `bm25`, `hybrid` (Reciprocal Rank Fusion, `k=60`), and `hybrid_rerank` (`BAAI/bge-reranker-base` cross-encoder, or lexical coverage/bigram reranker fallback offline).
3. **Self-Correction Loop (`src/graph.py`)** — LangGraph state machine (`retrieve -> generate -> verify -> rewrite -> retrieve`) with bounded retries (`MAX_RETRIES=2`) when sentence-level claim grounding falls below `FAITHFULNESS_THRESHOLD=0.60`. Falls back to a pure-Python state loop if `langgraph` is not installed.
4. **Generation (`src/llm.py`)** — Pluggable backend: Google Gemini free-tier API (`GEMINI_API_KEY`), local Ollama (`OLLAMA_MODEL`), or deterministic extractive sentence selector for offline testing.
5. **Evaluation (`src/eval.py`)** — Benchmarks all four retrieval modes across 40 grounded questions in `data/eval_questions.json` covering `exact_term`, `semantic`, `numeric`, and `multi_hop` queries. Reports `Recall@5`, `MRR@5`, keyword hit rate, faithfulness, average retries, and `p50`/`p95` latency.
6. **Serving & UI (`src/api.py`, `ui/`)** — FastAPI server (`/health`, `/retrieve`, `/query`, `/ingest`, `/metrics`) paired with a minimal React + Vite frontend displaying cited chunks, faithfulness score, retry count, and execution trace.

## Offline Verification Benchmark

Run on the included 8-document ML systems corpus (25 chunks, 40 questions) using the offline fallback stack (`tfidf_hash` + `simple_bm25` + `lexical_cross` + `extractive`):

| Mode | Recall@5 | MRR@5 | Keyword Hit | Faithfulness | Avg Retries | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.988 | 0.931 | 0.912 | 1.000 | 0.00 | 0.54 | 0.68 |
| `bm25` | 0.988 | 0.988 | 0.979 | 1.000 | 0.00 | 0.53 | 0.59 |
| `hybrid` | 0.988 | 1.000 | 0.979 | 1.000 | 0.00 | 0.58 | 0.65 |
| `hybrid_rerank` | 0.988 | 0.988 | 0.979 | 1.000 | 0.00 | 1.27 | 1.35 |

## Honest Trade-Offs and Limitations

- The table above uses the deterministic offline fallback on a compact 25-chunk corpus. Because the extractive generator copies sentences verbatim from retrieved chunks, faithfulness is `1.000` and retries remain `0.00`.
- Re-run `python -m src.ingest` and `python -m src.eval` after installing `requirements.txt` (with `sentence-transformers`, `faiss-cpu`, `langgraph`, and `GEMINI_API_KEY` set) on a larger corpus to measure true neural retrieval, cross-encoder latency, and LLM hallucination retry rates.
- Claim verification currently uses lexical token overlap (`>= 0.55`). Adding an NLI or LLM-as-a-judge verifier will improve semantic paraphrase detection at higher latency and cost.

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
```

Frontend (separate terminal):

```powershell
cd ui
npm install
npm run dev
```

Docker:

```powershell
docker compose up --build
```
