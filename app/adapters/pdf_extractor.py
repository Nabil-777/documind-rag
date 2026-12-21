from __future__ import annotations

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.errors.exceptions import ValidationError

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 300


def extract_pdf_text(data: bytes) -> str:
    """Text of a PDF with pages separated by form feeds, which the chunker maps to page numbers."""
    if len(data) > MAX_PDF_BYTES:
        raise ValidationError(f"PDF must be at most {MAX_PDF_BYTES // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF-"):
        raise ValidationError("File is not a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValidationError("Encrypted PDFs are not supported")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValidationError(f"PDF must have at most {MAX_PDF_PAGES} pages")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except PdfReadError as exc:
        raise ValidationError("PDF could not be read") from exc
    # Keep empty pages as separators so later page numbers stay right
    text = "\f".join(pages)
    if not text.replace("\f", "").strip():
        raise ValidationError("PDF has no extractable text (scanned documents need OCR first)")
    return text
