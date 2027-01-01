# Ablation Benchmark Results

Questions: 40 | Chunks: 25 | Top-K: 5
Backends: embed=`bge`, bm25=`rank_bm25`, rerank=`bge_reranker`, index=`faiss_ip`

| Mode | Recall@5 | MRR@5 | Keyword Hit | Faithfulness | Avg Retries | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.988 | 0.968 | 0.963 | 1.000 | 0.00 | 15.14 | 18.59 |
| `bm25` | 0.988 | 0.983 | 0.979 | 1.000 | 0.00 | 1.97 | 2.13 |
| `hybrid` | 1.000 | 1.000 | 0.979 | 1.000 | 0.00 | 14.97 | 16.76 |
| `hybrid_rerank` | 1.000 | 0.971 | 0.992 | 1.000 | 0.00 | 3001.52 | 3424.71 |
