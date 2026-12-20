"""Drives the real Streamlit app (app.py) headlessly with Streamlit's AppTest.

Gemini is replaced by an offline fake SDK client, so this exercises the whole UI +
backend path (upload -> index -> ask -> remove) without network access or an API key.
"""
import pytest
from streamlit.testing.v1 import AppTest

from backend import config
from helpers import AI_PAGES, CATS_PAGES, FakeGenaiClient, make_pdf

APP = str(config.BASE_DIR / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(config, "PERSIST_INDEX", False)
    monkeypatch.setattr("google.genai.Client", FakeGenaiClient)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def goto(at, page):
    at.radio(key="nav").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def click(at, label_start=None, key=None):
    btn = at.button(key=key) if key else next(b for b in at.button if b.label.startswith(label_start))
    btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def upload(at, files):
    goto(at, "Documents")
    at.file_uploader[0].set_value(files).run()
    return click(at, "Process")


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_home_page_renders_with_stats(app):
    html = texts(app.markdown)
    assert "Welcome to" in html and "Uploaded PDFs" in html and "Indexed chunks" in html
    assert not app.warning  # key is configured


def test_home_without_api_key_shows_setup_banner(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(config, "PERSIST_INDEX", False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and "GEMINI_API_KEY" in at.warning[0].value
    goto(at, "Chatbot")  # empty state, no crash
    goto(at, "Analytics")


def test_upload_multiple_pdfs_duplicates_and_errors(app):
    ai, cats = make_pdf(AI_PAGES), make_pdf(CATS_PAGES)
    at = upload(app, [("ai.pdf", ai, "application/pdf"), ("cats.pdf", cats, "application/pdf"),
                      ("copy.pdf", ai, "application/pdf"), ("broken.pdf", b"nope", "application/pdf")])
    store = at.session_state["store"]
    assert set(store.docs) == {"ai.pdf", "cats.pdf"}
    report = " | ".join(e.value for e in list(at.success) + list(at.warning) + list(at.error))
    assert "ai.pdf" in report and "3 pages" in report
    assert "duplicate" in report.lower() and "not a valid" in report
    assert store.index.ntotal == store.total_chunks > 0


def test_chat_answers_with_sources_then_clear(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf")])
    goto(app, "Chatbot")
    app.chat_input[0].set_value("What is machine learning?").run()
    assert not app.exception, [e.value for e in app.exception]
    msgs = app.chat_message
    assert [m.name for m in msgs][-2:] == ["user", "assistant"]
    assert "subset of AI" in msgs[-1].markdown[0].value
    assert any("ai.pdf" in str(m.value) and "p." in str(m.value) for m in msgs[-1].markdown)
    assert any("Retrieved context" in e.label for e in app.expander)
    log = app.session_state["query_log"]
    assert len(log) == 1 and log[0]["found"] and log[0]["top_score"] > 0.3
    click(app, "Clear chat")
    assert app.session_state["chat"] == [] and len(app.chat_message) == 0


def test_suggested_question_button_triggers_answer(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf")])
    goto(app, "Chatbot")
    click(app, key="sugg_0")
    assert app.session_state["nav"] == "Chatbot" and len(app.session_state["chat"]) == 2


def test_not_found_when_nothing_is_relevant(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf")])
    goto(app, "Chatbot")
    app.session_state["min_score"] = 0.9
    app.chat_input[0].set_value("completely unrelated volcano question").run()
    assert not app.exception
    assert config.NOT_FOUND_MESSAGE in app.chat_message[-1].markdown[0].value
    assert app.session_state["query_log"][0]["found"] is False


def test_remove_document_updates_index_and_pages(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf"), ("cats.pdf", make_pdf(CATS_PAGES), "application/pdf")])
    store = app.session_state["store"]
    cat_chunks = sum(1 for c in store.chunks if c["source"] == "cats.pdf")
    total = store.total_chunks
    click(app, key="rm_cats.pdf")
    store = app.session_state["store"]
    assert set(store.docs) == {"ai.pdf"} and store.total_chunks == total - cat_chunks == store.index.ntotal
    goto(app, "Chatbot")
    assert app.multiselect[0].value == ["ai.pdf"]


def test_summary_and_downloads(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf")])
    click(app, key="sum_ai.pdf")
    assert app.session_state["store"].docs["ai.pdf"]["summary"].startswith("## Overview")
    assert any("summar" in d.label.lower() for d in app.get("download_button"))


def test_analytics_after_questions(app):
    upload(app, [("ai.pdf", make_pdf(AI_PAGES), "application/pdf")])
    goto(app, "Chatbot")
    app.chat_input[0].set_value("What is RAG?").run()
    goto(app, "Analytics")
    html = texts(app.markdown)
    assert "Questions asked" in html and "Similarity score visualization" in html
    assert len(app.dataframe) >= 3
