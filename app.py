import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import streamlit as st
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "home_kitchen_products")
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_TOP_K = 5


def build_missing_collection_message(collection: str) -> str:
    return (
        f"Qdrant collection '{collection}' not found. "
        "Initialize database with:\n"
        f"python utils/prepare_dataset.py --input data/data.jsonl --collection {collection}"
    )


def ensure_collection_exists(client: QdrantClient, collection: str) -> None:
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
        raise RuntimeError(build_missing_collection_message(collection))


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def get_qdrant_client(url: str, api_key: str) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key or None)


def embed_query(embedder: SentenceTransformer, query: str) -> List[float]:
    vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=False)[0]
    vec = l2_normalize(vec)
    return vec.tolist()


def search_qdrant(client: QdrantClient, collection: str, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
    ensure_collection_exists(client, collection)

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
                "id": str(getattr(p, "id", "")),
                "score": float(getattr(p, "score", 0.0) or 0.0),
                "title": str(payload.get("title") or "Unknown title"),
                "parent_asin": str(payload.get("parent_asin") or "unknown_asin"),
                "chunk_text": chunk_text,
            }
        )
    return hits


def build_prompt(user_query: str, hits: List[Dict[str, Any]]) -> str:
    context_blocks: List[str] = []
    for idx, hit in enumerate(hits, start=1):
        context_blocks.append(
            f"[{idx}] Title: {hit['title']}\n"
            f"Parent ASIN: {hit['parent_asin']}\n"
            f"Content: {hit['chunk_text']}"
        )
    context = "\n\n".join(context_blocks)

    return (
        "You are a product assistant. Answer using only the provided context. "
        "If context is insufficient, say you do not have enough information. "
        "Citation rule: include source index citations like [1], [2] in the answer text. "
        "Do not make uncited factual claims.\n\n"
        f"Context:\n{context}\n\n"
        f"User question: {user_query}\n\n"
        "Answer:"
    )


def generate_with_llama3(prompt: str, ollama_url: str, model_name: str) -> str:
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    return str(data.get("response") or "").strip()


def ensure_answer_has_citations(answer: str, source_count: int) -> str:
    cleaned = (answer or "").strip()
    if not cleaned:
        if source_count > 0:
            refs = ", ".join(f"[{i}]" for i in range(1, min(3, source_count) + 1))
            return f"I could not generate a detailed response from the retrieved context. Citations: {refs}"
        return "I could not generate a detailed response from the retrieved context."

    matches = re.findall(r"\[(\d+)\]", cleaned)
    valid = [m for m in matches if 1 <= int(m) <= source_count]
    if valid:
        return cleaned

    if source_count > 0:
        refs = ", ".join(f"[{i}]" for i in range(1, min(3, source_count) + 1))
        return f"{cleaned}\n\nCitations: {refs}"
    return cleaned


def generate_response(
    user_query: str,
    embedder: SentenceTransformer,
    client: QdrantClient,
    collection: str,
    top_k: int,
    ollama_url: str,
    ollama_model: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    query_vector = embed_query(embedder, user_query)
    hits = search_qdrant(client, collection, query_vector, top_k)
    if not hits:
        return "I could not find relevant documents in the vector database.", []

    prompt = build_prompt(user_query, hits)
    answer = generate_with_llama3(prompt, ollama_url, ollama_model)
    answer = ensure_answer_has_citations(answer, len(hits))

    sources: List[Dict[str, Any]] = []
    for idx, hit in enumerate(hits, start=1):
        sources.append(
            {
                "index": idx,
                "title": hit["title"],
                "parent_asin": hit["parent_asin"],
            }
        )

    return answer, sources


def init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []


def render_history() -> None:
    for msg in st.session_state.history:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if role == "assistant":
                sources = msg.get("sources", [])
                if sources:
                    st.markdown("**Sources**")
                    lines: List[str] = []
                    for i, src in enumerate(sources, start=1):
                        index = src.get("index", i)
                        title = src.get("title", "Unknown title")
                        asin = src.get("parent_asin", "unknown_asin")
                        lines.append(f"{index}. `{asin}` | {title}")
                    st.markdown("\n".join(lines))


def main() -> None:
    st.set_page_config(page_title="Home Kitchen RAG Chatbot", layout="centered")
    st.title("Home Kitchen RAG Chatbot")
    st.write("Home & Kitchen Assistant - Ask questions about products ")

    with st.sidebar:
        st.subheader("Settings")
        qdrant_url = st.text_input("Qdrant URL", value=DEFAULT_QDRANT_URL)
        qdrant_api_key = st.text_input("Qdrant API Key", value=DEFAULT_QDRANT_API_KEY, type="password")
        collection = st.text_input("Collection", value=DEFAULT_COLLECTION)
        top_k = st.number_input("Top-K", min_value=1, max_value=20, value=DEFAULT_TOP_K, step=1)
        ollama_url = st.text_input("Ollama URL", value=DEFAULT_OLLAMA_URL)
        ollama_model = st.text_input("LLM Model", value=DEFAULT_OLLAMA_MODEL)

    init_state()
    render_history()

    with st.form("chat_form", clear_on_submit=True):
        user_query = st.text_input("Your question")
        submitted = st.form_submit_button("Submit")

    if submitted:
        query = (user_query or "").strip()
        if not query:
            st.warning("Please enter a question.")
            return

        st.session_state.history.append({"role": "user", "content": query})

        try:
            with st.spinner("Loading embedder and retrieving context..."):
                embedder = get_embedder(DEFAULT_EMBED_MODEL)
                client = get_qdrant_client(qdrant_url, qdrant_api_key)
                answer, sources = generate_response(
                    user_query=query,
                    embedder=embedder,
                    client=client,
                    collection=collection,
                    top_k=int(top_k),
                    ollama_url=ollama_url,
                    ollama_model=ollama_model,
                )
        except Exception as exc:
            answer = f"Request failed: {exc}"
            sources = []

        st.session_state.history.append({"role": "assistant", "content": answer, "sources": sources})
        st.rerun()


if __name__ == "__main__":
    main()
