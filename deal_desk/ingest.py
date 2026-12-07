"""Loads a contract from disk into plain text. .txt is read directly; .pdf is
extracted page by page with pypdf. No OCR -- scanned/image-only PDFs will yield
empty or near-empty text, which the orchestrator will report as unreadable."""

from __future__ import annotations

from pathlib import Path


def load_contract_text(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    raise ValueError(f"unsupported contract file type: {suffix} (expected .txt or .pdf)")
