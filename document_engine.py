"""Document text extraction. Google Docs is intentionally a future adapter."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path


def extract_text(name: str, content: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".txt":
        return content.decode("utf-8-sig", errors="replace").strip()
    if suffix == ".docx":
        from docx import Document
        doc = Document(BytesIO(content))
        chunks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            chunks.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        return "\n\n".join(chunks)
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    raise ValueError("Supported formats are TXT, DOCX, and PDF.")


def google_docs_integration_status() -> str:
    return "Future adapter: official Google Docs API + least-privilege OAuth, with explicit review before edits."
