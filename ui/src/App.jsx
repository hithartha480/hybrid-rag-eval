import { useState } from "react";

const MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"];

export default function App() {
  const [question, setQuestion] = useState("How does copy-on-write help shared system prompts in PagedAttention?");
  const [mode, setMode] = useState("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, mode, top_k: Number(topK) })
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }
      setResult(await res.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="container">
      <header className="header">
        <h1>hybrid-rag-eval</h1>
        <p>Self-correcting hybrid RAG pipeline with claim verification and ablation metrics.</p>
      </header>

      <form className="panel" onSubmit={handleSubmit}>
        <label>
          Question
          <textarea
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question over the indexed corpus..."
          />
        </label>

        <div className="controls">
          <label>
            Retrieval Mode
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              {MODES.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
          <label>
            Top K
            <input
              type="number"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(e.target.value)}
            />
          </label>
          <button type="submit" disabled={loading}>
            {loading ? "Running..." : "Run Query"}
          </button>
        </div>
      </form>

      {error && <div className="error">{error}</div>}

      {result && (
        <section className="results">
          <div className="panel">
            <div className="meta-row">
              <span className="badge">Faithfulness: {(result.faithfulness * 100).toFixed(0)}%</span>
              <span className="badge">Retries: {result.retry_count}</span>
              <span className="badge">Total: {result.total_ms} ms</span>
              <span className="badge">LLM: {result.llm_backend}</span>
            </div>
            <h2>Answer</h2>
            <p className="answer">{result.answer}</p>
          </div>

          <div className="panel">
            <h2>Execution Trace</h2>
            <ul className="trace">
              {result.trace.map((step, i) => (
                <li key={i}>
                  <strong>{step.step}</strong>{" "}
                  {step.ms !== undefined ? `(${step.ms} ms)` : ""}{" "}
                  {step.faithfulness !== undefined ? `— faithfulness ${step.faithfulness}` : ""}
                  {step.new_query ? `— "${step.new_query}"` : ""}
                </li>
              ))}
            </ul>
          </div>

          <div className="panel">
            <h2>Retrieved Chunks ({result.chunks.length})</h2>
            <div className="chunks">
              {result.chunks.map((c) => (
                <article key={c.id} className="chunk">
                  <div className="chunk-head">
                    <span>{c.id}</span>
                    <span>{c.source} · score {c.score}</span>
                  </div>
                  <p>{c.text}</p>
                </article>
              ))}
            </div>
          </div>
        </section>
      )}
    </main>
  );
}
