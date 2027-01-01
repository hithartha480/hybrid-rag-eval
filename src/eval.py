import json
import numpy as np

from src.config import BENCHMARKS_DIR, EVAL_PATH, TOP_K
from src.graph import SelfCorrectingRAG
from src.retriever import HybridRetriever, Mode


def recall_at_k(chunks: list[dict], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 0.0
    retrieved_sources = {c["source"] for c in chunks}
    hits = sum(1 for src in expected_sources if src in retrieved_sources)
    return hits / len(expected_sources)


def mrr_at_k(chunks: list[dict], expected_sources: list[str]) -> float:
    expected = set(expected_sources)
    for rank, chunk in enumerate(chunks, start=1):
        if chunk["source"] in expected:
            return 1.0 / rank
    return 0.0


def keyword_hit_rate(chunks: list[dict], expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 0.0
    combined = " ".join(c["text"].lower() for c in chunks)
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return hits / len(expected_keywords)


def run_ablation(top_k: int = TOP_K) -> dict:
    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    retriever = HybridRetriever(load_reranker=True)
    rag = SelfCorrectingRAG(retriever)
    modes: list[Mode] = ["dense", "bm25", "hybrid", "hybrid_rerank"]

    summary: dict[str, dict] = {}
    for mode in modes:
        recalls = []
        mrrs = []
        kw_hits = []
        faiths = []
        retries = []
        latencies = []
        by_cat: dict[str, list[float]] = {}

        for item in questions:
            res = rag.run(item["question"], mode=mode, top_k=top_k)
            r = recall_at_k(res["chunks"], item["expected_sources"])
            m = mrr_at_k(res["chunks"], item["expected_sources"])
            kw = keyword_hit_rate(res["chunks"], item.get("expected_keywords", []))
            recalls.append(r)
            mrrs.append(m)
            kw_hits.append(kw)
            faiths.append(res["faithfulness"])
            retries.append(res["retry_count"])
            latencies.append(res["total_ms"])
            cat = item.get("category", "general")
            by_cat.setdefault(cat, []).append(r)

        summary[mode] = {
            "recall_at_5": round(float(np.mean(recalls)), 4),
            "mrr_at_5": round(float(np.mean(mrrs)), 4),
            "keyword_hit_rate": round(float(np.mean(kw_hits)), 4),
            "faithfulness": round(float(np.mean(faiths)), 4),
            "avg_retries": round(float(np.mean(retries)), 4),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "category_recall": {cat: round(float(np.mean(vals)), 4) for cat, vals in sorted(by_cat.items())},
        }

    report = {
        "question_count": len(questions),
        "chunk_count": len(retriever.chunks),
        "top_k": top_k,
        "backends": {
            "embed": retriever.embed_backend,
            "bm25": retriever.bm25_backend,
            "rerank": retriever.rerank_backend,
            "index": retriever.meta.get("index_type", "unknown"),
        },
        "results": summary,
    }
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARKS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Ablation Benchmark Results",
        "",
        f"Questions: {report['question_count']} | Chunks: {report['chunk_count']} | Top-K: {top_k}",
        f"Backends: embed=`{report['backends']['embed']}`, bm25=`{report['backends']['bm25']}`, rerank=`{report['backends']['rerank']}`, index=`{report['backends']['index']}`",
        "",
        "| Mode | Recall@5 | MRR@5 | Keyword Hit | Faithfulness | Avg Retries | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, metrics in summary.items():
        lines.append(
            f"| `{mode}` | {metrics['recall_at_5']:.3f} | {metrics['mrr_at_5']:.3f} | "
            f"{metrics['keyword_hit_rate']:.3f} | {metrics['faithfulness']:.3f} | "
            f"{metrics['avg_retries']:.2f} | {metrics['p50_latency_ms']:.2f} | {metrics['p95_latency_ms']:.2f} |"
        )
    (BENCHMARKS_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    data = run_ablation()
    print((BENCHMARKS_DIR / "results.md").read_text(encoding="utf-8"))
