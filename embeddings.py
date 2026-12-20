"""Gemini embeddings and generation clients built on the current ``google-genai`` SDK.

The original notebook used ``google.generativeai`` which Google has deprecated, so
the same models (gemini-embedding-001 / gemini-2.5-flash) are called through
``google.genai`` instead.
"""
from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np

from . import config

_TASK_TYPES = {
    "retrieval_document": "RETRIEVAL_DOCUMENT",
    "retrieval_query": "RETRIEVAL_QUERY",
}


class GeminiError(Exception):
    """A Gemini API problem described in plain language."""


def _friendly(exc: Exception) -> GeminiError:
    msg = str(exc)
    low = msg.lower()
    code = getattr(exc, "code", None)
    if code in (400, 401, 403) and ("api key" in low or "api_key" in low or "permission" in low or code in (401, 403)):
        return GeminiError("The Gemini API key was rejected. Check GEMINI_API_KEY and that the Gemini API is enabled.")
    if code == 429 or "resource_exhausted" in low or "quota" in low:
        return GeminiError("Gemini rate limit or quota reached. Wait a minute and try again.")
    if code in (500, 502, 503, 504):
        return GeminiError("The Gemini service is temporarily unavailable. Please try again shortly.")
    if code == 404:
        return GeminiError(f"Gemini model not found. Check the model name in your settings. ({msg[:150]})")
    return GeminiError(f"Gemini request failed: {msg[:300]}")


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    low = str(exc).lower()
    return code in (429, 500, 502, 503, 504) or "resource_exhausted" in low or "unavailable" in low


def call_with_retry(fn: Callable, *, retries: int | None = None, base: float | None = None):
    """Run ``fn`` retrying transient Gemini errors with exponential backoff."""
    retries = config.API_MAX_RETRIES if retries is None else retries
    base = config.API_RETRY_BASE_SECONDS if base is None else base
    attempt = 0
    while True:
        try:
            return fn()
        except GeminiError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK raises several error classes
            if attempt < retries and _retryable(exc):
                time.sleep(base * (2**attempt))
                attempt += 1
                continue
            raise _friendly(exc) from exc


def make_client(api_key: str | None = None):
    key = api_key or config.get_api_key()
    if not key:
        raise GeminiError(
            "No Gemini API key configured. Add GEMINI_API_KEY to your .env file "
            "(see .env.example) or paste it in the sidebar settings."
        )
    from google import genai  # imported lazily so the module loads without the SDK

    return genai.Client(api_key=key)


class EmbeddingClient:
    """Embeds texts with Gemini; mirrors the notebook's ``embed_texts``."""

    def __init__(self, api_key: str | None = None, client=None, model: str | None = None, dim: int | None = None):
        self.client = client or make_client(api_key)
        self.model = model or config.EMBED_MODEL_NAME
        self.dim = dim or config.EMBED_DIM

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = "retrieval_document",
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Return a float32 array of shape ``(len(texts), dim)``.

        task_type: ``retrieval_document`` for chunks going into the index,
        ``retrieval_query`` for the user's question.
        """
        from google.genai import types

        task = _TASK_TYPES.get(task_type.lower())
        if task is None:
            raise ValueError(f"Unknown task_type: {task_type}")
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        batch_size = batch_size or config.EMBED_BATCH_SIZE

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            def _call(batch=batch):
                return self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
                )

            response = call_with_retry(_call)
            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise GeminiError("Gemini returned an unexpected number of embeddings.")
            vectors.extend(list(e.values) for e in embeddings)
            if progress:
                progress(min(start + batch_size, len(texts)), len(texts))
        return np.array(vectors, dtype="float32")


class GeminiGenerator:
    """Answer generation with Gemini 2.5 Flash (notebook's ``generate_answer``)."""

    def __init__(self, api_key: str | None = None, client=None, model: str | None = None):
        self.client = client or make_client(api_key)
        self.model = model or config.GEN_MODEL_NAME

    def generate(self, prompt: str) -> str:
        def _call():
            return self.client.models.generate_content(model=self.model, contents=prompt)

        response = call_with_retry(_call)
        text = getattr(response, "text", None)
        if not text or not text.strip():
            raise GeminiError("Gemini returned an empty response (the answer may have been blocked by safety filters).")
        return text.strip()
