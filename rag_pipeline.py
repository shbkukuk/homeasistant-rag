import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "home_kitchen_products")
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")


_EMBEDDER: SentenceTransformer = None
_CLIENT: QdrantClient = None


def _build_missing_collection_message(collection: str) -> str:
    return (
        f"Qdrant collection '{collection}' not found. "
        "Initialize database with:\n"
        f"python utils/prepare_dataset.py --input data/data.jsonl --collection {collection}"
    )


def _ensure_collection_exists(client: QdrantClient, collection: str) -> None:
    exists = False
    try:
        exists = bool(client.collection_exists(collection))
    except Exception:
        try:
            client.get_collection(collection_name=collection)
            exists = True
        except Exception:
            exists = False
    if not exists:
        raise RuntimeError(_build_missing_collection_message(collection))


def _get_embedder(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(model_name)
    return _EMBEDDER


def _get_client(url: str = DEFAULT_QDRANT_URL, api_key: str = DEFAULT_QDRANT_API_KEY) -> QdrantClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = QdrantClient(url=url, api_key=api_key or None)
    return _CLIENT


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def _embed_query(embedder: SentenceTransformer, query: str) -> List[float]:
    vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=False)[0]
    vec = _l2_normalize(vec)
    return vec.tolist()


def _search_qdrant(client: QdrantClient, collection: str, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
    _ensure_collection_exists(client, collection)

    points: List[Any] = []
    query_error: Optional[Exception] = None
    try:
        result = client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        points = list(getattr(result, "points", []) or [])
    except Exception as exc:
        query_error = exc

    if not points and query_error is not None and hasattr(client, "search"):
        try:
            points = client.search(
                collection_name=collection,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            raise query_error

    if query_error is not None and not points:
        raise query_error

    hits: List[Dict[str, Any]] = []
    for p in points:
        payload = getattr(p, "payload", None) or {}
        chunk_text = str(payload.get("chunk_text") or "").strip()
        if not chunk_text:
            continue
        hits.append(
            {
                "chunk_id": str(getattr(p, "id", "")),
                "score": float(getattr(p, "score", 0.0) or 0.0),
                "title": str(payload.get("title") or "Unknown title"),
                "parent_asin": str(payload.get("parent_asin") or "unknown_asin"),
                "text": chunk_text,
            }
        )
    return hits


def _build_prompt(query: str, hits: List[Dict[str, Any]]) -> str:
    context_blocks: List[str] = []
    for idx, hit in enumerate(hits, start=1):
        context_blocks.append(
            f"[{idx}] Title: {hit['title']}\n"
            f"Parent ASIN: {hit['parent_asin']}\n"
            f"Content: {hit['text']}"
        )
    context = "\n\n".join(context_blocks)

    return (
        "You are a product assistant. Use only the provided context. "
        "If the answer is not in context, reply that the information is not available in the catalog. "
        "Include citations like [1], [2] in your answer text for factual claims.\n\n"
        f"Context:\n{context}\n\n"
        f"User question: {query}\n\n"
        "Answer:"
    )


def _generate_with_llama3(prompt: str, ollama_url: str, model_name: str) -> str:
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    return str(data.get("response") or "").strip()


def _extract_citations_from_answer(answer_text: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    seen = set()

    for m in re.findall(r"\[(\d+)\]", answer_text or ""):
        idx = int(m)
        if idx < 1 or idx > len(hits):
            continue
        hit = hits[idx - 1]
        key = (hit.get("parent_asin"), hit.get("chunk_id"))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "index": idx,
                "parent_asin": hit.get("parent_asin", ""),
                "title": hit.get("title", ""),
                "chunk_id": hit.get("chunk_id", ""),
            }
        )

    for asin in re.findall(r"\bB0[A-Z0-9]{8}\b", (answer_text or "").upper()):
        if any(c.get("parent_asin") == asin for c in citations):
            continue
        for rank, hit in enumerate(hits, start=1):
            if str(hit.get("parent_asin", "")).upper() == asin:
                citations.append(
                    {
                        "index": rank,
                        "parent_asin": hit.get("parent_asin", ""),
                        "title": hit.get("title", ""),
                        "chunk_id": hit.get("chunk_id", ""),
                    }
                )
                break

    return citations


def answer(
    query: str,
    top_k: int = 5,
    return_trace: bool = False,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    qdrant_api_key: str = DEFAULT_QDRANT_API_KEY,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    embed_model: str = DEFAULT_EMBED_MODEL,
):
    total_start = time.perf_counter()

    embedder = _get_embedder(embed_model)
    client = _get_client(qdrant_url, qdrant_api_key)

    retrieval_start = time.perf_counter()
    query_vector = _embed_query(embedder, query)
    hits = _search_qdrant(client, collection, query_vector, top_k)
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000.0, 3)

    if not hits:
        final_answer = "I do not have enough information in the catalog to answer that question."
        trace = {
            "query": query,
            "retrieved_chunks": [],
            "final_prompt": "",
            "llm_answer": final_answer,
            "citations_emitted": [],
            "retrieval_ms": retrieval_ms,
            "llm_ms": 0.0,
            "total_ms": round((time.perf_counter() - total_start) * 1000.0, 3),
        }
        if return_trace:
            return final_answer, trace
        return final_answer

    prompt = _build_prompt(query, hits)

    llm_start = time.perf_counter()
    final_answer = _generate_with_llama3(prompt, ollama_url, ollama_model)
    llm_ms = round((time.perf_counter() - llm_start) * 1000.0, 3)

    citations = _extract_citations_from_answer(final_answer, hits)

    trace = {
        "query": query,
        "retrieved_chunks": [
            {
                "parent_asin": h.get("parent_asin"),
                "title": h.get("title"),
                "chunk_id": h.get("chunk_id"),
                "score": h.get("score"),
                "text": h.get("text", "")[:700],
            }
            for h in hits
        ],
        "final_prompt": prompt,
        "llm_answer": final_answer,
        "citations_emitted": citations,
        "retrieval_ms": retrieval_ms,
        "llm_ms": llm_ms,
        "total_ms": round((time.perf_counter() - total_start) * 1000.0, 3),
    }

    if return_trace:
        return final_answer, trace
    return final_answer
