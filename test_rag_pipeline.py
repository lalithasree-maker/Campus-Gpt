import numpy as np
import pytest

from backend import config
from backend.pdf_processor import PDFProcessingError
from backend.rag_pipeline import (
    DuplicateDocumentError,
    VectorStore,
    build_prompt,
    safe_filename,
)
from helpers import FAKE_DIM, FakeEmbedder, blank_pdf


def test_ingest_builds_index_and_saves_file(pipeline, ai_pdf, tmp_path):
    info = pipeline.ingest_pdf(ai_pdf, "AI_data.pdf")
    store = pipeline.store
    assert info["pages"] == 3 and info["chunks"] == store.total_chunks > 0
    assert store.index.ntotal == store.total_chunks == len(store.embeddings)
    assert (tmp_path / "up" / "AI_data.pdf").read_bytes() == ai_pdf
    assert store.total_pages == 3


def test_progress_callback_reaches_done(pipeline, ai_pdf):
    seen = []
    pipeline.ingest_pdf(ai_pdf, "a.pdf", progress=lambda s, f: seen.append((s, f)))
    assert seen[-1] == ("Done", 1.0)
    assert any(s == "Generating Gemini embeddings" for s, _ in seen)


def test_similarity_search_ranks_relevant_chunk_first(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "a.pdf")
    q = pipeline.embedder.embed_texts(["What is FAISS vector database cosine similarity"], "retrieval_query")
    hits = pipeline.store.search(q[0], top_k=3)
    assert hits[0]["page"] == 3 and "FAISS" in hits[0]["text"]
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.001 <= s <= 1.001 for s in scores)


def test_ask_returns_answer_sources_and_scores(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "a.pdf")
    res = pipeline.ask("What is reinforcement learning?")
    assert res["found"] and res["answer"].startswith("Fake answer")
    assert res["retrieved"] and all({"source", "page", "score", "text"} <= set(c) for c in res["retrieved"])
    prompt = pipeline.generator.prompts[-1]
    assert "[Source: a.pdf, Page:" in prompt and "What is reinforcement learning?" in prompt
    assert config.NOT_FOUND_MESSAGE in prompt


def test_embedder_uses_query_task_type_for_questions(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "a.pdf")
    pipeline.ask("What is RAG?")
    assert pipeline.embedder.calls[0][1] == "retrieval_document"
    assert pipeline.embedder.calls[-1][1] == "retrieval_query"


def test_irrelevant_question_is_not_sent_to_the_model(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "a.pdf")
    pipeline.min_score = 0.6
    res = pipeline.ask("zzzz qqqq xxxx")
    assert res["answer"] == config.NOT_FOUND_MESSAGE and not res["found"]
    assert res["retrieved"] == [] and pipeline.generator.prompts == []


def test_model_not_found_reply_is_flagged(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "a.pdf")
    pipeline.generator.reply = config.NOT_FOUND_MESSAGE
    assert pipeline.ask("What is RAG?")["found"] is False


def test_ask_with_empty_store_and_empty_question(pipeline):
    res = pipeline.ask("hello")
    assert not res["found"] and "Upload a PDF" in res["answer"]
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_multiple_pdfs_and_document_isolation(pipeline, ai_pdf, cats_pdf):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    pipeline.ingest_pdf(cats_pdf, "cats.pdf")
    assert set(pipeline.store.docs) == {"ai.pdf", "cats.pdf"}
    only_cats = pipeline.ask("How many hours does a cat sleep?", sources=["cats.pdf"])
    assert {c["source"] for c in only_cats["retrieved"]} == {"cats.pdf"}
    only_ai = pipeline.ask("How many hours does a cat sleep?", sources=["ai.pdf"], top_k=4)
    assert {c["source"] for c in only_ai["retrieved"]} <= {"ai.pdf"}
    assert "cats.pdf" not in pipeline.generator.prompts[-1]
    none = pipeline.ask("anything", sources=[])
    assert not none["found"] and "No documents are selected" in none["answer"]


def test_duplicate_content_is_rejected_and_same_name_is_renamed(pipeline, ai_pdf, cats_pdf):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    n = pipeline.store.total_chunks
    with pytest.raises(DuplicateDocumentError) as err:
        pipeline.ingest_pdf(ai_pdf, "copy_of_ai.pdf")
    assert err.value.existing_name == "ai.pdf" and pipeline.store.total_chunks == n
    info = pipeline.ingest_pdf(cats_pdf, "ai.pdf")  # different content, same name
    assert info["name"] == "ai (2).pdf"


def test_removal_reindexes_correctly_and_deletes_file(pipeline, ai_pdf, cats_pdf, tmp_path):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    pipeline.ingest_pdf(cats_pdf, "cats.pdf")
    total = pipeline.store.total_chunks
    cat_chunks = sum(1 for c in pipeline.store.chunks if c["source"] == "cats.pdf")
    assert pipeline.remove_document("cats.pdf") is True
    s = pipeline.store
    assert s.total_chunks == total - cat_chunks and s.index.ntotal == s.total_chunks == len(s.embeddings)
    assert "cats.pdf" not in s.docs and not (tmp_path / "up" / "cats.pdf").exists()
    res = pipeline.ask("cats sleep hours vaccinations")
    assert all(c["source"] == "ai.pdf" for c in res["retrieved"])
    # the index rows still line up with the chunks after removal
    q = pipeline.embedder.embed_texts(["FAISS vector database"], "retrieval_query")[0]
    assert "FAISS" in s.search(q, 1)[0]["text"]
    assert pipeline.remove_document("cats.pdf") is False
    pipeline.remove_document("ai.pdf")
    assert s.total_chunks == 0 and s.index.ntotal == 0
    assert pipeline.ask("anything")["found"] is False


def test_failed_ingest_leaves_store_untouched(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    before = pipeline.store.total_chunks
    with pytest.raises(PDFProcessingError):
        pipeline.ingest_pdf(b"garbage", "bad.pdf")
    with pytest.raises(PDFProcessingError):
        pipeline.ingest_pdf(blank_pdf(), "scan.pdf")
    with pytest.raises(PDFProcessingError):
        pipeline.ingest_pdf(b"", "empty.pdf")

    class Boom(FakeEmbedder):
        def embed_texts(self, *a, **k):
            raise RuntimeError("api down")

    pipeline.embedder = Boom()
    with pytest.raises(RuntimeError):
        pipeline.ingest_pdf(make_unique_pdf(), "new.pdf")
    assert pipeline.store.total_chunks == before and set(pipeline.store.docs) == {"ai.pdf"}


def make_unique_pdf():
    from helpers import make_pdf

    return make_pdf(["A completely different document about volcanoes and lava flows."])


def test_persistence_roundtrip(pipeline, ai_pdf, cats_pdf, tmp_path):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    pipeline.ingest_pdf(cats_pdf, "cats.pdf")
    pipeline.summarize_document("ai.pdf")
    loaded = VectorStore.load(tmp_path / "data", dim=FAKE_DIM)
    assert loaded.total_chunks == pipeline.store.total_chunks and set(loaded.docs) == {"ai.pdf", "cats.pdf"}
    assert loaded.index.ntotal == loaded.total_chunks
    assert loaded.docs["ai.pdf"]["summary"]
    q = pipeline.embedder.embed_texts(["hours a cat sleeps"], "retrieval_query")[0]
    assert loaded.search(q, 1)[0]["source"] == "cats.pdf"
    assert VectorStore.load(tmp_path / "data", dim=128).total_chunks == 0  # mismatched dim ignored
    assert VectorStore.load(tmp_path / "nothing", dim=FAKE_DIM).total_chunks == 0
    (tmp_path / "data" / "store.json").write_text("{broken")
    assert VectorStore.load(tmp_path / "data", dim=FAKE_DIM).total_chunks == 0


def test_summary_is_cached_and_suggestions_parse(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    pipeline.generator.reply = "## Overview\nShort."
    assert pipeline.summarize_document("ai.pdf") == "## Overview\nShort."
    pipeline.generator.reply = "changed"
    assert pipeline.summarize_document("ai.pdf") == "## Overview\nShort."  # cached
    assert pipeline.summarize_document("ai.pdf", force=True) == "changed"
    with pytest.raises(KeyError):
        pipeline.summarize_document("nope.pdf")
    pipeline.generator.reply = "1. What is AI?\n- What is machine learning?\nnot a question\n"
    assert pipeline.suggest_questions() == ["What is AI?", "What is machine learning?"]

    class Broken:
        def generate(self, prompt):
            raise RuntimeError("x")

    pipeline.generator = Broken()
    assert pipeline.suggest_questions() == config.DEFAULT_SUGGESTIONS[:4]


def test_short_followup_uses_previous_question_for_retrieval(pipeline, ai_pdf):
    pipeline.ingest_pdf(ai_pdf, "ai.pdf")
    history = [{"role": "user", "content": "What is FAISS vector database?"}, {"role": "assistant", "content": "x"}]
    pipeline.ask("explain more", chat_history=history)
    embedded_query = pipeline.embedder.calls[-1][0][0]
    assert embedded_query == "What is FAISS vector database? explain more"
    pipeline.ask("A long enough standalone question here", chat_history=history)
    assert pipeline.embedder.calls[-1][0][0] == "A long enough standalone question here"
    assert "Assistant: x" in pipeline.generator.prompts[-1]


def test_build_prompt_keeps_only_recent_history():
    history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
    prompt = build_prompt("Q?", [{"source": "a.pdf", "page": 2, "text": "T"}], history)
    assert "q9" in prompt and "q3" not in prompt and "[Source: a.pdf, Page: 2]" in prompt


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd.pdf"
    assert safe_filename("My Notes (1).PDF") == "My Notes (1).PDF"
    assert safe_filename("we<ir>d?.pdf") == "we_ir_d_.pdf"


def test_vector_store_validates_shapes():
    store = VectorStore(8)
    with pytest.raises(ValueError):
        store.add_document({"name": "x"}, [{"id": 0, "source": "x", "page": 1, "text": "t"}], np.zeros((2, 8), "float32"))
    with pytest.raises(ValueError):
        store.add_document({"name": "x"}, [{"id": 0, "source": "x", "page": 1, "text": "t"}], np.zeros((1, 4), "float32"))
