"""Streamlit session state: pipeline construction and query log."""
from __future__ import annotations

import time

import streamlit as st

from backend import config
from backend.embeddings import EmbeddingClient, GeminiError, GeminiGenerator, make_client
from backend.rag_pipeline import RAGPipeline, VectorStore

PAGES = ["Home", "Chatbot", "Documents", "Analytics"]


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("nav", "Home")
    ss.setdefault("chat", [])            # [{"role", "content", "result"?, "error"?}]
    ss.setdefault("query_log", [])       # one entry per answered question (analytics)
    ss.setdefault("top_k", config.TOP_K)
    ss.setdefault("min_score", config.MIN_SCORE)
    ss.setdefault("uploader_n", 0)
    ss.setdefault("upload_report", [])
    ss.setdefault("scope", None)


def effective_api_key() -> str | None:
    return (st.session_state.get("api_key_input") or "").strip() or config.get_api_key()


def get_pipeline() -> RAGPipeline:
    """One pipeline per browser session; the store persists, Gemini clients follow the API key."""
    ss = st.session_state
    if "store" not in ss:
        ss.store = VectorStore.load(config.DATA_DIR, config.EMBED_DIM) if config.PERSIST_INDEX else VectorStore(config.EMBED_DIM)
    key = effective_api_key()
    if "pipeline" not in ss or ss.get("pipeline_key") != key:
        embedder = generator = None
        ss.client_error = None
        if key:
            try:
                client = make_client(key)
                embedder, generator = EmbeddingClient(client=client), GeminiGenerator(client=client)
            except GeminiError as exc:  # e.g. SDK problem; the UI explains it
                ss.client_error = str(exc)
        ss.pipeline = RAGPipeline(
            ss.store,
            embedder,
            generator,
            upload_dir=config.UPLOAD_DIR if config.PERSIST_INDEX else None,
            persist_dir=config.DATA_DIR if config.PERSIST_INDEX else None,
        )
        ss.pipeline_key = key
    pipeline = ss.pipeline
    pipeline.top_k, pipeline.min_score = int(ss.top_k), float(ss.min_score)
    return pipeline


def record_query(result: dict) -> None:
    candidates = result.get("candidates", [])
    top = max((c["score"] for c in candidates), default=0.0)
    retrieved = result.get("retrieved", [])
    st.session_state.query_log.append(
        {
            "time": time.strftime("%H:%M:%S"),
            "question": result["question"],
            "found": result["found"],
            "top_score": top,
            "mean_score": sum(c["score"] for c in retrieved) / len(retrieved) if retrieved else 0.0,
            "n_retrieved": len(retrieved),
            "latency": result.get("latency", 0.0),
            "chunks": [{"source": c["source"], "page": c["page"], "score": c["score"]} for c in candidates],
        }
    )


def docs_changed() -> None:
    """Called after documents are added/removed so dependent UI state is refreshed."""
    ss = st.session_state
    ss.pop("suggestions", None)
    ss.scope = None
