"""Document ingestion and chunking.

Supports multiple file formats via a per-extension loader registry:
PDF, DOCX, HTML, Markdown, plain text, CSV, JSON, LaTeX, reStructuredText.

Pipeline: load documents from data/papers -> extract text -> split into
overlapping chunks with source metadata attached to each chunk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


# --- per-format loaders -----------------------------------------------------


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _load_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _load_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _load_json(path: Path) -> str:
    # Flatten JSON into readable "key: value" lines so both retrievers can
    # match on field names and values.
    data = json.loads(path.read_text(encoding="utf-8"))
    lines: list[str] = []

    def walk(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}{k}." if isinstance(v, (dict, list)) else f"{prefix}{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{prefix}{i}." if isinstance(v, (dict, list)) else prefix.rstrip("."))
        else:
            lines.append(f"{prefix.rstrip('.')}: {obj}")

    walk(data)
    return "\n".join(lines)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


LOADERS: dict[str, Callable[[Path], str]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".html": _load_html,
    ".htm": _load_html,
    ".json": _load_json,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
    ".csv": _load_text,
    ".tsv": _load_text,
    ".tex": _load_text,
    ".rst": _load_text,
}

SUPPORTED_EXTENSIONS = set(LOADERS)


def load_document(path: Path) -> str:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return loader(path)


def load_corpus(data_dir: Path | None = None) -> dict[str, str]:
    """Load every supported file in the corpus directory.

    Unsupported or unreadable files are skipped (logged to stdout) rather than
    failing the whole index build.
    """
    data_dir = data_dir or settings.data_dir
    docs: dict[str, str] = {}
    for path in sorted(data_dir.glob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = load_document(path).strip()
        except Exception as e:
            print(f"[ingest] skipping {path.name}: {e.__class__.__name__}: {e}")
            continue
        if text:
            docs[path.name] = text
    return docs


def chunk_corpus(docs: dict[str, str]) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for source, text in docs.items():
        for piece in splitter.split_text(text):
            chunks.append(Chunk(text=piece, source=source, chunk_id=len(chunks)))
    return chunks
