"""Zero-daemon local RAG: sliding-window chunking, Ollama embeddings, and NumPy/keyword hybrid search."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
import numpy as np

import db

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "all-minilm")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_chars: int = 1000,
    overlap: int = 180,
) -> list[dict[str, Any]]:
    """Split extracted document pages into overlapping chunks while preserving page citations."""
    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    step = max(200, chunk_chars - overlap)

    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue
        if len(text) <= chunk_chars:
            chunks.append(
                {
                    "page_number": page["page_number"],
                    "label": page["label"],
                    "chunk_index": chunk_idx,
                    "text": text,
                }
            )
            chunk_idx += 1
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_chars)
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    {
                        "page_number": page["page_number"],
                        "label": page["label"],
                        "chunk_index": chunk_idx,
                        "text": snippet,
                    }
                )
                chunk_idx += 1
            if end >= len(text):
                break
            start += step
    return chunks


def _pack_vector(vec: list[float]) -> bytes:
    """Serialize an embedding list to compact float32 bytes for SQLite BLOB storage."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tobytes()


async def embed_texts(
    texts: list[str],
    embed_model: str = DEFAULT_EMBED_MODEL,
    unload_after: bool = True,
) -> list[bytes] | None:
    """Call Ollama /api/embed to compute normalized float32 embeddings, returning None if unavailable."""
    if not texts:
        return []
    vectors: list[bytes] = []
    batch_size = 16
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            for idx in range(0, len(texts), batch_size):
                batch = texts[idx : idx + batch_size]
                is_last = idx + batch_size >= len(texts)
                payload: dict[str, Any] = {
                    "model": embed_model,
                    "input": batch,
                    # Unload the tiny embedding model after indexing to preserve RAM for MATLAB & chat
                    "keep_alive": "0" if (unload_after and is_last) else "1m",
                }
                resp = await client.post(f"{OLLAMA_BASE_URL}/api/embed", json=payload)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                embs = data.get("embeddings") or []
                if len(embs) != len(batch):
                    return None
                vectors.extend(_pack_vector(v) for v in embs)
        return vectors
    except Exception:
        return None


def _lexical_score(query_tokens: set[str], chunk_text: str) -> float:
    """Compute a normalized keyword overlap score that works even without embeddings."""
    if not query_tokens:
        return 0.0
    chunk_tokens = set(_TOKEN_RE.findall(chunk_text.lower()))
    if not chunk_tokens:
        return 0.0
    overlap = len(query_tokens & chunk_tokens)
    return overlap / max(1.0, len(query_tokens) ** 0.7)


async def retrieve_relevant_chunks(
    query: str,
    *,
    doc_ids: list[str] | None = None,
    top_k: int = 4,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> list[dict[str, Any]]:
    """Retrieve top-k relevant document chunks using hybrid vector + keyword ranking."""
    chunks = db.get_chunks(doc_ids=doc_ids)
    if not chunks:
        return []

    query_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 1}
    has_any_embedding = any(c.get("embedding") is not None for c in chunks)

    query_vec: np.ndarray | None = None
    if has_any_embedding and query.strip():
        packed = await embed_texts([query], embed_model=embed_model, unload_after=True)
        if packed and len(packed) == 1:
            query_vec = np.frombuffer(packed[0], dtype=np.float32)

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk in chunks:
        lex = _lexical_score(query_tokens, chunk["text"])
        vec_score = 0.0
        if query_vec is not None and chunk.get("embedding"):
            chunk_vec = np.frombuffer(chunk["embedding"], dtype=np.float32)
            if chunk_vec.shape == query_vec.shape:
                vec_score = float(np.dot(query_vec, chunk_vec))
        combined = (0.72 * vec_score + 0.28 * lex) if query_vec is not None else lex
        scored.append((combined, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    results: list[dict[str, Any]] = []
    for score, chunk in scored[:top_k]:
        results.append(
            {
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "label": chunk["label"],
                "score": round(float(score), 4),
                "text": chunk["text"],
                "excerpt": chunk["text"][:220].replace("\n", " ").strip(),
            }
        )
    return results
