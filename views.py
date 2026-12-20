"""The four CampusGPT pages: Home, Chatbot, Documents, Analytics."""
from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st

from backend import config
from backend.embeddings import GeminiError
from backend.pdf_processor import PDFProcessingError
from backend.rag_pipeline import DuplicateDocumentError

from . import components as ui
from .state import docs_changed, get_pipeline, record_query


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def go(page: str) -> None:
    st.session_state.nav = page


def need_key_banner(pipeline) -> None:
    if pipeline.ready:
        return
    err = st.session_state.get("client_error")
    st.warning(
        err
        or "No Gemini API key found. Add `GEMINI_API_KEY` to your `.env` file (see `.env.example`) or paste a key "
        "under **Settings** in the sidebar. Browsing existing documents works without a key; uploading and asking questions needs one."
    )


def ask_suggestion(question: str) -> None:
    st.session_state.pending_question = question
    st.session_state.nav = "Chatbot"


# --------------------------------------------------------------------------- #
# Page 1: Home
# --------------------------------------------------------------------------- #
def home() -> None:
    pipeline = get_pipeline()
    store = pipeline.store
    ui.render(
        """
        <div class="hero"><span class="hero-badge">RAG · GEMINI 2.5 FLASH · FAISS</span>
        <h1>Welcome to <span>CampusGPT</span></h1>
        <p>Upload your textbooks, notes and question banks, then ask questions in plain language. CampusGPT retrieves the most
        relevant passages with FAISS similarity search and lets Gemini answer strictly from your documents, with the source file,
        page number and similarity score for every answer.</p></div>
        """
    )
    need_key_banner(pipeline)

    questions = len(st.session_state.query_log)
    ui.stat_cards(
        [
            ("file", "Uploaded PDFs", store.total_documents, "documents indexed", ""),
            ("pages", "Processed pages", store.total_pages, "pages with extractable text", "blue"),
            ("layers", "Indexed chunks", store.total_chunks, f"{config.CHUNK_SIZE}-word chunks in FAISS", "cyan"),
            ("chat", "Questions asked", questions, "in this session", "green"),
        ]
    )

    ui.section_title("Quick navigation")
    cols = st.columns(4)
    targets = [
        ("Chatbot", "Ask your PDFs", ":material/forum:"),
        ("Documents", "Upload PDFs", ":material/upload_file:"),
        ("Analytics", "View analytics", ":material/monitoring:"),
    ]
    for col, (page, label, icon_) in zip(cols, targets):
        col.button(f"{label}", icon=icon_, key=f"qn_{page}", on_click=go, args=(page,), use_container_width=True)
    cols[3].button(
        "Try a question", icon=":material/auto_awesome:", key="qn_try", use_container_width=True,
        on_click=ask_suggestion, args=(config.DEFAULT_SUGGESTIONS[0],), disabled=store.total_documents == 0,
    )

    ui.section_title("Recently uploaded documents")
    if not store.docs:
        ui.empty_state("No documents yet", "Open the Documents page and upload one or more PDFs to get started.")
    else:
        recent = sorted(store.docs.values(), key=lambda d: d["uploaded_at"], reverse=True)[:5]
        ui.render("".join(ui.doc_row(d) for d in recent))

    ui.section_title("How CampusGPT works")
    steps = [
        ("PDF upload", "Multiple PDFs, validated"), ("Text extraction", "Page by page with PyPDF"),
        ("Chunking", "Overlapping word chunks"), ("Gemini embeddings", "gemini-embedding-001"),
        ("FAISS index", "Cosine similarity"), ("Retrieval", "Top-k relevant chunks"),
        ("Gemini answer", "Grounded, with citations"),
    ]
    ui.render(
        '<div class="steps">'
        + "".join(f'<div class="step"><span class="n">{i}</span><b>{escape(t)}</b>{escape(d)}</div>' for i, (t, d) in enumerate(steps, 1))
        + "</div>"
    )


# --------------------------------------------------------------------------- #
# Page 2: Chatbot
# --------------------------------------------------------------------------- #
def _chat_markdown(chat: list[dict]) -> str:
    lines = ["# CampusGPT chat history", f"_Exported {datetime.now():%d %b %Y, %H:%M}_", ""]
    for msg in chat:
        if msg["role"] == "user":
            lines += ["## You", msg["content"], ""]
        else:
            lines += ["## CampusGPT", msg["content"], ""]
            result = msg.get("result")
            if result and result["retrieved"]:
                lines.append("**Sources:**")
                lines += [f"- {c['source']}, page {c['page']} (similarity {c['score']:.3f})" for c in result["retrieved"]]
                lines.append("")
    return "\n".join(lines)


def _chat_json(chat: list[dict]) -> str:
    return json.dumps(
        [
            {
                "role": m["role"],
                "content": m["content"],
                **(
                    {"sources": [{k: c[k] for k in ("source", "page", "score", "text")} for c in m["result"]["retrieved"]]}
                    if m.get("result")
                    else {}
                ),
            }
            for m in chat
        ],
        indent=2,
        ensure_ascii=False,
    )


def _render_answer_extras(result: dict) -> None:
    retrieved, candidates = result["retrieved"], result["candidates"]
    if result["found"] and retrieved:
        best: dict[tuple, float] = {}
        for c in retrieved:
            key = (c["source"], c["page"])
            best[key] = max(best.get(key, 0), c["score"])
        chips = "".join(ui.chip(f"{s} · p.{p} · {sc:.2f}", "blue") for (s, p), sc in best.items())
        ui.render(f"<div>{chips}</div>")
    elif result["answer"] and (candidates or retrieved):
        ui.render(f"<div>{ui.chip('Not found in the selected documents', 'amber')}</div>")

    shown = retrieved or candidates
    if shown:
        label = "Retrieved context" if retrieved else "Closest matches (below relevance threshold)"
        top = max(c["score"] for c in shown)
        with st.expander(f"{label} · {len(shown)} chunks · top similarity {top:.3f} · {result['latency']:.1f}s"):
            ui.render("".join(ui.context_block(c, i) for i, c in enumerate(shown, 1)))


def _answer(pipeline, question: str, scope: list[str]) -> None:
    ss = st.session_state
    history = [{"role": m["role"], "content": m["content"]} for m in ss.chat if not m.get("error")]
    ss.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents and asking Gemini..."):
                result = pipeline.ask(question, chat_history=history, sources=scope)
        except GeminiError as exc:
            st.error(str(exc))
            ss.chat.append({"role": "assistant", "content": f"⚠️ {exc}", "error": True})
            return
        except Exception as exc:  # noqa: BLE001 - never crash the page on an unexpected failure
            st.error(f"Something went wrong while answering: {exc}")
            ss.chat.append({"role": "assistant", "content": f"⚠️ {exc}", "error": True})
            return
        st.markdown(result["answer"])
        _render_answer_extras(result)
    ss.chat.append({"role": "assistant", "content": result["answer"], "result": result})
    record_query(result)


def chatbot() -> None:
    ss = st.session_state
    pipeline = get_pipeline()
    store = pipeline.store
    ui.page_header("AI Chatbot", "Ask anything about your uploaded PDFs. Answers are grounded in the retrieved passages.")
    need_key_banner(pipeline)

    if not store.docs:
        ui.empty_state("Upload a PDF to start chatting", "CampusGPT answers only from your documents. Add one on the Documents page.")
        st.button("Go to Documents", icon=":material/upload_file:", on_click=go, args=("Documents",), type="primary")
        return

    names = list(store.docs)
    top = st.columns([3, 1, 1, 1])
    scope = top[0].multiselect(
        "Search in", names, default=names, key="scope_select", help="Restrict retrieval to specific documents to keep them isolated."
    )
    top[1].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if top[1].button("Clear chat", icon=":material/delete_sweep:", use_container_width=True, disabled=not ss.chat):
        ss.chat = []
        st.rerun()
    top[2].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    top[2].download_button(
        "Chat (.md)", _chat_markdown(ss.chat), "campusgpt_chat.md", "text/markdown", icon=":material/download:",
        use_container_width=True, disabled=not ss.chat,
    )
    top[3].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    top[3].download_button(
        "Chat (.json)", _chat_json(ss.chat), "campusgpt_chat.json", "application/json", icon=":material/data_object:",
        use_container_width=True, disabled=not ss.chat,
    )

    if "suggestions" not in ss:
        ss.suggestions = config.DEFAULT_SUGGESTIONS[:4]
    with st.expander("Suggested questions", expanded=not ss.chat, icon=":material/lightbulb:"):
        cols = st.columns(2)
        for i, q in enumerate(ss.suggestions):
            cols[i % 2].button(q, key=f"sugg_{i}", on_click=ask_suggestion, args=(q,), use_container_width=True, disabled=not pipeline.ready)
        if st.button("Generate suggestions from my documents", icon=":material/auto_awesome:", disabled=not pipeline.ready):
            with st.spinner("Reading your documents..."):
                try:
                    ss.suggestions = pipeline.suggest_questions(scope or names)
                except GeminiError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()

    for msg in ss.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("result"):
                _render_answer_extras(msg["result"])

    pending = ss.pop("pending_question", None)
    typed = st.chat_input("Ask a question about your documents...", disabled=not pipeline.ready)
    question = pending or typed
    if question:
        if not pipeline.ready:
            st.error("Add a Gemini API key first (see the banner above).")
        else:
            _answer(pipeline, question, scope)
            st.rerun()  # redraw so Clear/Download buttons reflect the new message


# --------------------------------------------------------------------------- #
# Page 3: Documents
# --------------------------------------------------------------------------- #
def _process_uploads(pipeline, files) -> None:
    ss = st.session_state
    report = []
    for f in files:
        with st.status(f"Processing {f.name}", expanded=True) as status:
            bar = st.progress(0.0)

            def progress(stage: str, frac: float, bar=bar, status=status) -> None:
                bar.progress(min(frac, 1.0), text=stage)

            try:
                info = pipeline.ingest_pdf(f.getvalue(), f.name, progress=progress)
                msg = f"{info['pages']} pages, {info['chunks']} chunks indexed."
                if info["name"] != f.name:
                    msg += f" Stored as '{info['name']}' because a different file already used that name."
                report.append((f.name, "success", msg))
                status.update(label=f"{f.name}: indexed", state="complete", expanded=False)
            except DuplicateDocumentError as exc:
                report.append((f.name, "warning", f"Skipped duplicate. {exc}"))
                status.update(label=f"{f.name}: duplicate skipped", state="complete", expanded=False)
            except (PDFProcessingError, GeminiError) as exc:
                report.append((f.name, "error", str(exc)))
                status.update(label=f"{f.name}: failed", state="error", expanded=False)
            except Exception as exc:  # noqa: BLE001
                report.append((f.name, "error", f"Unexpected error: {exc}"))
                status.update(label=f"{f.name}: failed", state="error", expanded=False)
    ss.upload_report = report
    ss.uploader_n += 1  # resets the file uploader
    docs_changed()
    st.rerun()


def _remove(pipeline, name: str) -> None:
    pipeline.remove_document(name)
    docs_changed()
    st.session_state.upload_report = [(name, "success", "Removed and the FAISS index was rebuilt.")]


def documents() -> None:
    ss = st.session_state
    pipeline = get_pipeline()
    store = pipeline.store
    ui.page_header("Document Management", "Upload PDFs, review what is indexed, create summaries and remove documents.")
    need_key_banner(pipeline)

    files = st.file_uploader(
        "Drop PDF files here", type=["pdf"], accept_multiple_files=True, key=f"uploader_{ss.uploader_n}",
        help=f"Up to {config.MAX_UPLOAD_MB} MB per file. Text-based PDFs only (scanned images have no text to extract).",
    )
    if st.button(
        f"Process {len(files)} file(s)" if files else "Process files", icon=":material/rocket_launch:", type="primary",
        disabled=not files or not pipeline.ready,
    ):
        _process_uploads(pipeline, files)

    for name, level, message in ss.upload_report:
        getattr(st, level)(f"**{name}**: {message}")

    ui.section_title(f"Indexed documents ({store.total_documents})")
    if not store.docs:
        ui.empty_state("Nothing indexed yet", "Upload a PDF above. Text extraction, chunking, embedding and indexing run automatically.")
        return

    summaries = {n: d["summary"] for n, d in store.docs.items() if d.get("summary")}
    if summaries:
        combined = "\n\n---\n\n".join(f"# {n}\n\n{s}" for n, s in summaries.items())
        st.download_button("Download all summaries (.md)", combined, "campusgpt_summaries.md", "text/markdown", icon=":material/download:")

    for name, info in list(store.docs.items()):
        ui.render(ui.doc_row(info))
        c1, c2, c3 = st.columns([1.3, 1.3, 3])
        if c1.button("Summarize" if not info.get("summary") else "Regenerate", key=f"sum_{name}", icon=":material/summarize:",
                     disabled=not pipeline.ready, use_container_width=True):
            with st.spinner(f"Summarizing {name}..."):
                try:
                    pipeline.summarize_document(name, force=True)
                except GeminiError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        with c2.popover("Remove", icon=":material/delete:", use_container_width=True):
            st.write(f"Remove **{name}** and rebuild the index?")
            st.button("Yes, remove", key=f"rm_{name}", type="primary", on_click=_remove, args=(pipeline, name))
        if info.get("summary"):
            with st.expander(f"Summary of {name}"):
                st.markdown(info["summary"])
                st.download_button(
                    "Download summary (.md)", f"# Summary: {name}\n\n{info['summary']}\n",
                    f"{os.path.splitext(name)[0]}_summary.md", "text/markdown", key=f"dl_{name}", icon=":material/download:",
                )
        st.write("")


# --------------------------------------------------------------------------- #
# Page 4: Analytics
# --------------------------------------------------------------------------- #
def analytics() -> None:
    pipeline = get_pipeline()
    store = pipeline.store
    log = st.session_state.query_log
    ui.page_header("Analytics", "Document statistics, retrieval quality and similarity scores.")

    answered = [q for q in log if q["found"]]
    avg_top = sum(q["top_score"] for q in log) / len(log) if log else 0
    avg_lat = sum(q["latency"] for q in log) / len(log) if log else 0
    ui.stat_cards(
        [
            ("file", "Documents", store.total_documents, f"{store.total_pages} pages processed", ""),
            ("layers", "Indexed chunks", store.total_chunks, f"{sum(d['words'] for d in store.docs.values()):,} words", "cyan"),
            ("chat", "Questions asked", len(log), f"{len(answered)} answered from documents", "blue"),
            ("target", "Avg. top similarity", f"{avg_top:.3f}", "best chunk per question", "green"),
            ("clock", "Avg. response time", f"{avg_lat:.1f}s", "retrieval + generation", ""),
        ]
    )

    ui.section_title("Document statistics")
    if store.docs:
        df = pd.DataFrame(
            [
                {
                    "Document": d["name"], "Pages": d["pages"], "Pages with text": d["pages_with_text"], "Chunks": d["chunks"],
                    "Words": d["words"], "Size (KB)": round(d["size_bytes"] / 1024), "Uploaded": ui.fmt_time(d["uploaded_at"]),
                    "Summary": "Yes" if d.get("summary") else "No",
                }
                for d in store.docs.values()
            ]
        )
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.caption("Chunks per document")
        st.bar_chart(df.set_index("Document")["Chunks"], color="#8B5CF6", height=260)
    else:
        ui.empty_state("No documents indexed", "Upload PDFs on the Documents page to see statistics.")

    ui.section_title("Retrieval statistics")
    if not log:
        ui.empty_state("No questions yet", "Ask something on the Chatbot page. Similarity and usage charts will appear here.")
    else:
        all_chunks = [c for q in log for c in q["chunks"]]
        scores = [c["score"] for c in all_chunks]
        left, right = st.columns(2)
        with left:
            st.caption("Similarity of the top result per question (chronological)")
            st.line_chart(pd.DataFrame({"Top similarity": [q["top_score"] for q in log]}), color="#3B82F6", height=260)
        with right:
            st.caption("Distribution of similarity scores across all retrieved chunks")
            bins = pd.cut(pd.Series(scores), bins=[-1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01],
                          labels=["<0.30", "0.30-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70-0.80", ">0.80"])
            st.bar_chart(bins.value_counts().sort_index(), color="#8B5CF6", height=260)

        ui.section_title("Similarity score visualization")
        usage = Counter(c["source"] for q in log for c in q["chunks"])
        best = {s: max(c["score"] for q in log for c in q["chunks"] if c["source"] == s) for s in usage}
        rows = "".join(
            f'<div class="hbar-row"><span class="name">{escape(s)}</span>{ui.score_bar(best[s])}<span>{n}×</span></div>'
            for s, n in usage.most_common()
        )
        st.caption("Best similarity per document and how many times it was retrieved")
        ui.render(f'<div class="card">{rows}</div>')

        ui.section_title("Question log")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Time": q["time"], "Question": q["question"], "Answered from docs": "Yes" if q["found"] else "No",
                     "Top similarity": round(q["top_score"], 3), "Chunks used": q["n_retrieved"], "Latency (s)": round(q["latency"], 2)}
                    for q in reversed(log)
                ]
            ),
            hide_index=True, use_container_width=True,
        )

    ui.section_title("Processing information")
    info = pd.DataFrame(
        [
            ("Embedding model", config.EMBED_MODEL_NAME), ("Embedding dimension", config.EMBED_DIM),
            ("Generation model", config.GEN_MODEL_NAME), ("Chunk size / overlap", f"{config.CHUNK_SIZE} / {config.CHUNK_OVERLAP} words"),
            ("Top-k retrieved", pipeline.top_k), ("Relevance threshold", pipeline.min_score),
            ("Vector index", "FAISS IndexFlatIP (cosine similarity)"), ("Index persisted to disk", "Yes" if config.PERSIST_INDEX else "No (session only)"),
        ],
        columns=["Setting", "Value"],
    )
    st.dataframe(info.astype(str), hide_index=True, use_container_width=True)
