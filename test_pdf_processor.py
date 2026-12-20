import pytest

from backend.pdf_processor import PDFProcessingError, chunk_pages, clean_text, load_multiple_pdfs, load_pdf
from helpers import blank_pdf


def test_load_pdf_extracts_pages_with_source_and_page_numbers(ai_pdf):
    pages, total = load_pdf(ai_pdf, source_name="ai.pdf")
    assert total == 3 and len(pages) == 3
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert all(p["source"] == "ai.pdf" for p in pages)
    assert "Machine Learning" in pages[0]["text"]


def test_load_pdf_from_path_and_multiple(tmp_path, ai_pdf, cats_pdf):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(ai_pdf)
    b.write_bytes(cats_pdf)
    pages = load_multiple_pdfs([str(a), str(b)])
    assert {p["source"] for p in pages} == {"a.pdf", "b.pdf"}
    assert len(pages) == 4


def test_clean_text_removes_control_characters():
    assert "\x7f" not in clean_text("Supervised\x7f Learning:\x00 The model")


def test_corrupt_pdf_gives_friendly_error():
    with pytest.raises(PDFProcessingError, match="not a valid"):
        load_pdf(b"this is not a pdf at all", source_name="bad.pdf")


def test_scanned_pdf_without_text_gives_friendly_error():
    with pytest.raises(PDFProcessingError, match="No extractable text"):
        load_pdf(blank_pdf(), source_name="scan.pdf")


def test_missing_file_gives_friendly_error(tmp_path):
    with pytest.raises(PDFProcessingError):
        load_pdf(str(tmp_path / "missing.pdf"))


def test_chunking_overlap_and_page_integrity():
    words = " ".join(f"w{i}" for i in range(100))
    pages = [{"source": "s.pdf", "page": 7, "text": words}, {"source": "s.pdf", "page": 8, "text": "short page"}]
    chunks = chunk_pages(pages, chunk_size=40, overlap=10)
    assert [c["page"] for c in chunks] == [7, 7, 7, 8]
    assert chunks[0]["text"].split()[-10:] == chunks[1]["text"].split()[:10]
    assert [c["id"] for c in chunks] == [0, 1, 2, 3]
    assert chunk_pages(pages, 40, 10, start_id=50)[0]["id"] == 50
    covered = set()
    for c in chunks[:3]:
        covered.update(c["text"].split())
    assert covered == set(words.split())


def test_chunking_validates_parameters():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=10, overlap=10)  # would loop forever in the notebook version
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=0)
