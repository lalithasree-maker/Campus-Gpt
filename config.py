"""Central configuration. Secrets come from the environment (.env locally)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Models (same as the original notebook) ---------------------------------
GEN_MODEL_NAME = os.getenv("GEN_MODEL_NAME", "gemini-2.5-flash")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "gemini-embedding-001")
# gemini-embedding-001 natively returns 3072 dims; 768 is supported and 4x smaller.
EMBED_DIM = _int("EMBED_DIM", 768)

# --- Chunking / retrieval (notebook defaults) -------------------------------
CHUNK_SIZE = _int("CHUNK_SIZE", 150)      # words per chunk
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 30)  # words shared between chunks
TOP_K = _int("TOP_K", 4)
# Below this cosine similarity a chunk is not considered relevant at all.
MIN_SCORE = _float("MIN_SCORE", 0.30)
HISTORY_TURNS = 6  # last 3 exchanges are sent to the model

# --- API behaviour ----------------------------------------------------------
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 50)
API_MAX_RETRIES = _int("API_MAX_RETRIES", 4)
API_RETRY_BASE_SECONDS = _float("API_RETRY_BASE_SECONDS", 2.0)

# --- Files ------------------------------------------------------------------
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 50)
# true  -> the index is saved to DATA_DIR and survives restarts (best for local use)
# false -> each browser session keeps its own private, temporary index (best for a public demo)
PERSIST_INDEX = os.getenv("PERSIST_INDEX", "true").strip().lower() not in ("0", "false", "no", "off")

NOT_FOUND_MESSAGE = "I couldn't find that information in the uploaded PDF(s)."

DEFAULT_SUGGESTIONS = [
    "Summarize the main ideas of this document.",
    "What are the key definitions I should remember?",
    "Give me 5 possible exam questions with short answers.",
    "Explain the most important concept in simple words.",
]


def get_api_key() -> str | None:
    """Return the Gemini API key from the environment, never from source code."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None
