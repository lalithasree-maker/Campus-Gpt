"""PDF loading and chunking (modules 1 and 2 of the original notebook)."""
from __future__ import annotations

import hashlib
import io
import os
import re
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .config import CHUNK_OVERLAP, CHUNK_SIZE

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PDFProcessingError(Exception):
    """Raised with a user-friendly message when a PDF cannot be processed."""


def clean_text(text: str) -> str:
    """Remove stray control characters (e.g. the \\x7f bullets seen in the notebook)."""
    text = text.replace("\u2022", "•")
    text = _CONTROL_CHARS.sub(" ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pdf(file_path_or_obj: str | os.PathLike | BinaryIO | bytes, source_name: str | None = None):
    """Extract text from a PDF page by page.

    Returns ``[{"source": filename, "page": 1, "text": "..."}, ...]`` – pages
    without any extractable text are skipped.  Raises ``PDFProcessingError`` with a
    readable message for corrupt, encrypted or image-only (scanned) PDFs.
    """
    if isinstance(file_path_or_obj, (bytes, bytearray)):
        stream: str | BinaryIO = io.BytesIO(bytes(file_path_or_obj))
        default_name = "document.pdf"
    else:
        stream = file_path_or_obj  # type: ignore[assignment]
        default_name = (
            os.path.basename(str(file_path_or_obj))
            if isinstance(file_path_or_obj, (str, os.PathLike))
            else "document.pdf"
        )
    source = source_name or default_name

    try:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:  # noqa: BLE001 - pypdf raises various errors here
                ok = 0
            if not ok:
                raise PDFProcessingError(f"'{source}' is password-protected and cannot be read.")
        pages = list(reader.pages)
    except PDFProcessingError:
        raise
    except FileNotFoundError as exc:
        raise PDFProcessingError(f"File not found: {source}") from exc
    except (PdfReadError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise PDFProcessingError(f"'{source}' is not a valid or readable PDF ({exc}).") from exc
    except Exception as exc:  # noqa: BLE001 - pypdf can raise many exception types
        raise PDFProcessingError(f"'{source}' could not be opened ({exc}).") from exc

    pages_data = []
    for number, page in enumerate(pages, start=1):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - skip an unreadable page, keep the rest
            text = ""
        if text:
            pages_data.append({"source": source, "page": number, "text": text})

    if not pages_data:
        raise PDFProcessingError(
            f"No extractable text found in '{source}'. It may be a scanned/image-only PDF."
        )
    return pages_data, len(pages)


def load_multiple_pdfs(file_paths):
    """Load and combine page data from several PDFs (notebook-compatible)."""
    all_pages = []
    for path in file_paths:
        pages, _ = load_pdf(path)
        all_pages.extend(pages)
    return all_pages


def chunk_pages(pages_data, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP, start_id: int = 0):
    """Split page-level text into overlapping word chunks.

    Returns ``[{"id", "text", "source", "page"}, ...]``.  Every chunk stays inside
    one page, so page citations are always exact.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    chunk_id = start_id
    for page in pages_data:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunks.append(
                {
                    "id": chunk_id,
                    "text": " ".join(words[start:end]),
                    "source": page["source"],
                    "page": page["page"],
                }
            )
            chunk_id += 1
            if end >= len(words):
                break
            start = end - overlap
    return chunks
