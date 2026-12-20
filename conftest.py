import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

from backend.rag_pipeline import RAGPipeline, VectorStore  # noqa: E402
from helpers import AI_PAGES, CATS_PAGES, FAKE_DIM, FakeEmbedder, FakeGenerator, make_pdf  # noqa: E402


@pytest.fixture
def ai_pdf():
    return make_pdf(AI_PAGES)


@pytest.fixture
def cats_pdf():
    return make_pdf(CATS_PAGES)


@pytest.fixture
def pipeline(tmp_path):
    store = VectorStore(FAKE_DIM)
    return RAGPipeline(
        store, FakeEmbedder(), FakeGenerator(), upload_dir=tmp_path / "up", persist_dir=tmp_path / "data", min_score=0.2
    )
