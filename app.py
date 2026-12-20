"""CampusGPT - AI-powered question answering over PDFs (RAG with Gemini + FAISS).

Run with:  streamlit run app.py
"""
from __future__ import annotations

from html import escape

import streamlit as st

from backend import config
from frontend import components as ui
from frontend import views
from frontend.state import PAGES, get_pipeline, init_state

st.set_page_config(page_title="CampusGPT", page_icon="🎓", layout="wide", initial_sidebar_state="auto")
ui.load_css()
init_state()

ICONS = {"Home": "home", "Chatbot": "forum", "Documents": "folder_open", "Analytics": "monitoring"}

with st.sidebar:
    ui.render(ui.brand_html())
    st.radio(
        "Navigation", PAGES, key="nav", label_visibility="collapsed",
        format_func=lambda page: f":material/{ICONS[page]}: {page}",
    )

    pipeline = get_pipeline()
    connected = pipeline.ready
    ui.render(
        f"""
        <div class="side-status">
        <div class="row"><span>Gemini API</span>{ui.chip("Connected", "green") if connected else ui.chip("No key", "amber")}</div>
        <div class="row"><span>Documents</span><b>{pipeline.store.total_documents}</b></div>
        <div class="row"><span>Chunks</span><b>{pipeline.store.total_chunks}</b></div>
        <div class="row"><span>Model</span><b>{escape(config.GEN_MODEL_NAME)}</b></div>
        </div>
        """
    )
    with st.expander("Settings", icon=":material/tune:"):
        st.text_input(
            "Gemini API key (this session only)", type="password", key="api_key_input", placeholder="Optional if set in .env",
            help="Kept in memory for this browser session only. Never written to disk.",
        )
        st.slider("Chunks to retrieve (top-k)", 1, 10, key="top_k")
        st.slider("Relevance threshold", 0.0, 0.9, key="min_score", step=0.05,
                  help="Chunks below this cosine similarity are ignored. Questions with no relevant chunk are answered with 'not found'.")

{"Home": views.home, "Chatbot": views.chatbot, "Documents": views.documents, "Analytics": views.analytics}[st.session_state.nav]()
