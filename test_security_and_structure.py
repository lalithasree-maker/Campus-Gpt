"""Guards the project's security rules and required structure."""
import re

from backend import config

ROOT = config.BASE_DIR
SOURCE_FILES = [p for p in ROOT.rglob("*") if p.suffix in {".py", ".toml", ".yaml", ".md", ".txt", ".css", ".example"}
                and not any(part in {".git", "__pycache__", ".pytest_cache", "venv", ".venv"} for part in p.parts)]
KEY_PATTERNS = [r"AIza[0-9A-Za-z_\-]{30,}", r"\bAQ\.[0-9A-Za-z_\-]{30,}", r"GEMINI_API_KEY\s*=\s*['\"][A-Za-z0-9_\-\.]{20,}['\"]"]


def test_no_api_key_is_hardcoded_anywhere():
    for path in SOURCE_FILES:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in KEY_PATTERNS:
            assert not re.search(pattern, text), f"possible API key in {path.relative_to(ROOT)}"


def test_env_handling_files_exist():
    assert "GEMINI_API_KEY" in (ROOT / ".env.example").read_text()
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignored and ".streamlit/secrets.toml" in ignored


def test_required_structure_present():
    for rel in ["app.py", "backend/__init__.py", "backend/config.py", "backend/pdf_processor.py", "backend/embeddings.py",
                "backend/rag_pipeline.py", "frontend/styles.css", "uploads", "tests", ".env.example", ".gitignore",
                "requirements.txt", "README.md"]:
        assert (ROOT / rel).exists(), rel


def test_no_todo_or_placeholder_markers():
    for path in SOURCE_FILES:
        if path.suffix == ".py" and path.parent.name != "tests":
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"#\s*(TODO|FIXME)|NotImplementedError|^\s*pass\s*$", text, re.M), path.name
