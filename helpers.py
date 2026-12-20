"""Test helpers: PDF generation and offline fakes for the Gemini API."""
from __future__ import annotations

import hashlib
import io
import re
from types import SimpleNamespace

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FAKE_DIM = 64


def make_pdf(pages: list[str]) -> bytes:
    """Build a text PDF where each list item is one page (wrapped to width)."""
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for raw in text.split("\n"):
            words, line = raw.split(" "), ""
            for w in words:
                if len(line) + len(w) > 90:
                    pdf.drawString(50, y, line)
                    y -= 14
                    line = ""
                line = f"{line} {w}".strip()
            pdf.drawString(50, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def blank_pdf(n_pages: int = 2) -> bytes:
    """A PDF whose pages contain no text (like a scan)."""
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    for _ in range(n_pages):
        pdf.rect(50, 50, 100, 100)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def _vec(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype="float32")
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return v


class FakeEmbedder:
    """Deterministic bag-of-words embedder with the same interface as EmbeddingClient."""

    def __init__(self, dim: int = FAKE_DIM):
        self.dim = dim
        self.calls = []

    def embed_texts(self, texts, task_type="retrieval_document", batch_size=None, progress=None):
        self.calls.append((list(texts), task_type))
        out = np.array([_vec(t, self.dim) for t in texts], dtype="float32").reshape(len(texts), self.dim)
        if progress:
            progress(len(texts), len(texts))
        return out


class FakeGenerator:
    def __init__(self, reply: str = "Fake answer (Source: x.pdf, Page: 1)."):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


class FakeGenaiClient:
    """Mimics the parts of ``google.genai.Client`` that CampusGPT uses."""

    def __init__(self, *args, **kwargs):
        self.embed_calls = []
        self.fail_times = 0
        self.models = SimpleNamespace(embed_content=self._embed, generate_content=self._generate)

    def _embed(self, model, contents, config=None):
        self.embed_calls.append((model, list(contents), config))
        if self.fail_times:
            self.fail_times -= 1
            err = RuntimeError("429 RESOURCE_EXHAUSTED")
            err.code = 429
            raise err
        dim = getattr(config, "output_dimensionality", None) or FAKE_DIM
        return SimpleNamespace(embeddings=[SimpleNamespace(values=_vec(t, dim).tolist()) for t in contents])

    def _generate(self, model, contents):
        if "write 4 different" in contents or "different, specific" in contents:
            return SimpleNamespace(text="What is AI?\nWhat is machine learning?\nWhat is RAG?\nWhat are embeddings?")
        if "study summary" in contents:
            return SimpleNamespace(text="## Overview\nA summary.\n## Key Points\n- one (p. 1)")
        return SimpleNamespace(text="Machine learning is a subset of AI (Source: AI_data_sample.pdf, Page: 1).")


AI_PAGES = [
    "Introduction to Artificial Intelligence\n"
    "1. What is Artificial Intelligence? Artificial Intelligence (AI) is a branch of computer science that focuses on "
    "creating machines and software capable of performing tasks that normally require human intelligence. These tasks "
    "include understanding language, recognizing images, making decisions, solving problems, learning from experience, "
    "and interacting with users.\n"
    "2. AI, Machine Learning and Deep Learning. Artificial Intelligence (AI) is the broad field of building intelligent "
    "systems. Machine Learning (ML) is a subset of AI in which systems learn patterns from data instead of relying only "
    "on explicitly written rules. Deep Learning is a subset of ML that uses neural networks with multiple layers to "
    "learn complex patterns from large amounts of data.\n"
    "3. Types of Machine Learning. Supervised Learning: the model learns from labeled examples such as spam detection "
    "and house-price prediction. Unsupervised Learning: the model discovers patterns or groups in unlabeled data, for "
    "example clustering customers. Reinforcement Learning: an agent learns by interacting with an environment and "
    "receiving rewards or penalties.\n"
    "4. Neural Networks. A neural network is a machine learning model inspired by biological neurons. It contains "
    "interconnected nodes organized into layers. During training, the network adjusts its parameters to reduce "
    "prediction errors.",
    "Generative AI and Modern AI Systems\n"
    "5. What is Generative AI? Generative AI is a class of AI systems that can create new content based on patterns "
    "learned from training data. It can generate text, images, audio, video, software code and summaries.\n"
    "6. Large Language Models (LLMs). Large Language Models are AI models trained on large collections of text. They "
    "can answer questions, summarize documents, translate text and generate code. Examples include GPT and Gemini.\n"
    "7. Retrieval-Augmented Generation (RAG). RAG combines information retrieval with text generation. Relevant "
    "passages are retrieved from a knowledge source and given to an LLM as context so that its answer is grounded in "
    "real documents.",
    "Embeddings, Vector Databases and RAG\n"
    "8. Embeddings. An embedding converts text into a vector of numbers so that texts with similar meaning are close "
    "together in vector space.\n"
    "9. Vector Databases. A vector database such as FAISS stores embeddings and quickly finds the nearest vectors "
    "using similarity search, for example cosine similarity.\n"
    "10. Key Takeaway. AI is a broad field that includes Machine Learning and Deep Learning. Technologies such as "
    "embeddings, vector databases and RAG make it possible to build AI systems that work with private, domain-specific "
    "information.",
]

CATS_PAGES = [
    "Cat Care Handbook\nCats need fresh water every day. A healthy adult cat sleeps between twelve and sixteen hours. "
    "Feline vaccinations protect against rabies and panleukopenia. Scratching posts keep claws healthy.",
]
