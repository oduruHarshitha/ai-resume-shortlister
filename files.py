"""Read text out of PDF, DOCX and plain-text resumes."""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Optional, Union

Source = Union[str, Path, bytes, BinaryIO]


def _read_pdf(raw: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(raw: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(raw))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def extract_text(source: Source, filename: Optional[str] = None) -> str:
    """Return the plain text of a ``.pdf``, ``.docx`` or ``.txt`` resume.

    ``source`` may be a path, raw bytes or a file-like object (e.g. a Streamlit upload).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        raw = path.read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = source.read()
        filename = filename or getattr(source, "name", None)

    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        return _read_pdf(raw)
    if ext == ".docx":
        return _read_docx(raw)
    if ext == ".doc":
        raise ValueError("Legacy .doc files are not supported - please save the file as .docx or .pdf.")
    return raw.decode("utf-8", errors="ignore")
