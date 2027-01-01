import os
import re

import httpx

from src.config import GEMINI_MODEL, LLM_PROVIDER, OLLAMA_MODEL, OLLAMA_URL
from src.ingest import STOPWORDS, tokenize


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def extractive_answer(query: str, chunks: list[dict], max_sentences: int = 3) -> str:
    if not chunks:
        return "Insufficient context found to answer the question."
    q_terms = {t for t in tokenize(query) if t not in STOPWORDS}
    scored: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    for rank, chunk in enumerate(chunks[:4]):
        rank_bonus = 0.25 / (rank + 1)
        for sent in _split_sentences(chunk["text"]):
            key = sent.lower()
            if key in seen:
                continue
            seen.add(key)
            s_terms = set(tokenize(sent))
            overlap = len(q_terms & s_terms) / max(1, len(q_terms))
            score = overlap + rank_bonus
            scored.append((score, sent, chunk["id"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = scored[:max_sentences]
    if not selected:
        return chunks[0]["text"][:300]
    return " ".join(f"{sent} [{cid}]" for _, sent, cid in selected)


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['id']} | {c['source']}]\n{c['text']}" for c in chunks)


def generate_answer(query: str, chunks: list[dict]) -> tuple[str, str]:
    provider = LLM_PROVIDER
    if provider == "auto":
        if os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.getenv("OLLAMA_MODEL"):
            provider = "ollama"
        else:
            provider = "extractive"

    if provider == "gemini":
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        prompt = (
            "Answer the question using only the provided context. "
            "Cite chunk ids in brackets like [doc_0] after each factual claim. "
            "If the context is insufficient, state what is missing.\n\n"
            f"Context:\n{_format_context(chunks)}\n\nQuestion: {query}"
        )
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return (resp.text or "").strip(), "gemini"

    if provider == "ollama":
        prompt = (
            "Answer using only the provided context and cite chunk ids in brackets.\n\n"
            f"Context:\n{_format_context(chunks)}\n\nQuestion: {query}"
        )
        resp = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip(), "ollama"

    return extractive_answer(query, chunks), "extractive"
