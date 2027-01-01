import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from src.config import (
    CHUNKS_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DENSE_NPY_PATH,
    EMBED_BACKEND,
    EMBED_MODEL,
    FAISS_PATH,
    HASH_DIM,
    INDEX_META_PATH,
    PROCESSED_DIR,
    RAW_DIR,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_%\-\.]+", text.lower())


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_words(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        segment = words[start : start + size]
        if segment:
            chunks.append(" ".join(segment))
        if start + size >= len(words):
            break
    return chunks


def _hash_vec(text: str, idf: dict[str, float] | None = None, dim: int = HASH_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype="float32")
    tokens = [t for t in tokenize(text) if t not in STOPWORDS]
    if not tokens:
        return vec
    counts: dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    for tok, tf in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = (1.0 + math.log(tf)) * (idf.get(tok, 1.0) if idf else 1.0)
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def compute_idf(texts: list[str]) -> dict[str, float]:
    n = len(texts)
    df: dict[str, int] = {}
    for text in texts:
        for tok in set(t for t in tokenize(text) if t not in STOPWORDS):
            df[tok] = df.get(tok, 0) + 1
    return {tok: math.log((n + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}


def _resolve_embed_backend() -> str:
    if EMBED_BACKEND in {"bge", "tfidf_hash"}:
        return EMBED_BACKEND
    try:
        import sentence_transformers

        _ = sentence_transformers
        return "bge"
    except ImportError:
        return "tfidf_hash"


def encode_texts(texts: list[str], backend: str, idf: dict[str, float] | None = None) -> np.ndarray:
    if backend == "bge":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL)
        arr = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr, dtype="float32")
    return np.vstack([_hash_vec(t, idf=idf) for t in texts]).astype("float32")


def build_index(raw_dir: Path = RAW_DIR) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        text = read_document(path)
        for idx, content in enumerate(chunk_words(text)):
            records.append(
                {
                    "id": f"{path.stem}_{idx}",
                    "source": path.name,
                    "text": content,
                }
            )

    if not records:
        raise ValueError(f"No .txt, .md, or .pdf files found in {raw_dir}")

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    backend = _resolve_embed_backend()
    texts = [r["text"] for r in records]
    idf = compute_idf(texts) if backend == "tfidf_hash" else None
    embeddings = encode_texts(texts, backend=backend, idf=idf)

    np.save(str(DENSE_NPY_PATH), embeddings)
    index_type = "numpy_ip"
    try:
        import faiss

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(FAISS_PATH))
        index_type = "faiss_ip"
    except ImportError:
        pass

    meta = {
        "chunk_count": len(records),
        "embed_backend": backend,
        "embed_model": EMBED_MODEL if backend == "bge" else "tfidf_signed_hash_384",
        "index_type": index_type,
        "dim": int(embeddings.shape[1]),
        "idf": idf or {},
    }
    INDEX_META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    summary = build_index()
    print(json.dumps({k: v for k, v in summary.items() if k != "idf"}, indent=2))
