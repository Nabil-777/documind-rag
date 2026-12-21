from __future__ import annotations

import re

# One separator per page break: an empty page ("\f\f") must still advance the page number
PAGE_SPLIT_RE = re.compile(r"\f|\n---page---\n", re.IGNORECASE)


def _split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    words = paragraph.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for word in words:
        add_len = len(word) + (1 if current else 0)
        if current and cur_len + add_len > max_chars:
            chunks.append(" ".join(current))
            # Keep trailing overlap words
            tail: list[str] = []
            tail_len = 0
            for w in reversed(current):
                if tail_len + len(w) + 1 > overlap:
                    break
                tail.insert(0, w)
                tail_len += len(w) + 1
            current = tail
            cur_len = sum(len(w) for w in current) + max(0, len(current) - 1)
        current.append(word)
        cur_len += len(word) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(content: str, *, max_chars: int = 450, overlap: int = 80) -> list[tuple[int, str]]:
    pages = PAGE_SPLIT_RE.split(content)
    results: list[tuple[int, str]] = []
    for page_idx, page_text in enumerate(pages, start=1):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        buf = ""
        for para in paragraphs:
            if len(para) > max_chars:
                if buf:
                    results.append((page_idx, buf))
                    buf = ""
                for sub in _split_long_paragraph(para, max_chars, overlap):
                    results.append((page_idx, sub))
                continue
            if buf and len(buf) + len(para) + 2 > max_chars:
                results.append((page_idx, buf))
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf:
            results.append((page_idx, buf))
    return results
