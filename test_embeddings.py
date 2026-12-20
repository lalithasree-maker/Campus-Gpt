"""Exercises the real EmbeddingClient / GeminiGenerator code against a fake SDK client."""
import numpy as np
import pytest

from backend import embeddings as emb
from backend.embeddings import EmbeddingClient, GeminiError, GeminiGenerator
from helpers import FAKE_DIM, FakeGenaiClient


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(emb.time, "sleep", lambda s: None)


def test_embed_texts_batches_and_shapes():
    fake = FakeGenaiClient()
    client = EmbeddingClient(client=fake, dim=FAKE_DIM)
    out = client.embed_texts([f"text {i}" for i in range(7)], batch_size=3)
    assert out.shape == (7, FAKE_DIM) and out.dtype == np.float32
    assert [len(c[1]) for c in fake.embed_calls] == [3, 3, 1]
    cfg = fake.embed_calls[0][2]
    assert cfg.task_type == "RETRIEVAL_DOCUMENT" and cfg.output_dimensionality == FAKE_DIM
    assert fake.embed_calls[0][0] == "gemini-embedding-001"


def test_query_task_type_and_progress_and_empty():
    fake = FakeGenaiClient()
    client = EmbeddingClient(client=fake, dim=FAKE_DIM)
    progress = []
    client.embed_texts(["a", "b"], task_type="retrieval_query", batch_size=1, progress=lambda d, t: progress.append((d, t)))
    assert fake.embed_calls[0][2].task_type == "RETRIEVAL_QUERY" and progress == [(1, 2), (2, 2)]
    assert client.embed_texts([]).shape == (0, FAKE_DIM)
    with pytest.raises(ValueError):
        client.embed_texts(["a"], task_type="bogus")


def test_transient_errors_are_retried_then_succeed():
    fake = FakeGenaiClient()
    fake.fail_times = 2
    out = EmbeddingClient(client=fake, dim=FAKE_DIM).embed_texts(["hello"])
    assert out.shape == (1, FAKE_DIM) and len(fake.embed_calls) == 3


def test_persistent_rate_limit_becomes_friendly_error():
    fake = FakeGenaiClient()
    fake.fail_times = 99
    with pytest.raises(GeminiError, match="rate limit"):
        EmbeddingClient(client=fake, dim=FAKE_DIM).embed_texts(["hello"])


def test_bad_key_error_is_friendly():
    err = RuntimeError("API key not valid. Please pass a valid API key.")
    err.code = 400
    assert "key was rejected" in str(emb._friendly(err))


def test_generator_returns_text_and_rejects_empty():
    fake = FakeGenaiClient()
    gen = GeminiGenerator(client=fake)
    assert "Machine learning" in gen.generate("What is ML?")
    fake.models.generate_content = lambda model, contents: type("R", (), {"text": ""})()
    with pytest.raises(GeminiError, match="empty"):
        gen.generate("x")


def test_missing_api_key_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(emb.config, "get_api_key", lambda: None)
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        emb.make_client()
