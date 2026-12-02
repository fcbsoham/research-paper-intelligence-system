"""Text cleaning for text extracted from academic PDFs."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*([a-z])")
_SPACES = re.compile(r"[ \t\u00a0]+")
_PARA_SPLIT = re.compile(r"\n\s*\n")


def clean_text(text: str) -> str:
    """Normalize one page of text.

    Applies NFKC (expands ligatures), removes control chars and soft hyphens,
    repairs words hyphenated across line breaks, joins wrapped lines inside
    paragraphs, and collapses whitespace. Paragraph breaks (blank lines) are kept.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    paragraphs = []
    for para in _PARA_SPLIT.split(text):
        para = _SPACES.sub(" ", para.replace("\n", " ")).strip()
        if para:
            paragraphs.append(para)
    return "\n\n".join(paragraphs)


def _normalize_line(line: str) -> str:
    return _SPACES.sub(" ", re.sub(r"\d+", "#", line.lower())).strip()


def remove_repeated_headers_footers(
    pages: list[str], edge_paragraphs: int = 2, min_fraction: float = 0.4, max_len: int = 120
) -> list[str]:
    """Drop short paragraphs repeated at page edges (running headers, footers, page numbers).

    Only the first/last ``edge_paragraphs`` of each page are candidates, and only
    when they appear (digits normalized) on at least ``min_fraction`` of pages
    and on >= 3 pages. Documents with fewer than 3 pages are returned unchanged.
    """
    if len(pages) < 3:
        return pages
    split = [[p.strip() for p in _PARA_SPLIT.split(t) if p.strip()] for t in pages]
    counts: Counter[str] = Counter()
    for paras in split:
        edges = set(paras[:edge_paragraphs]) | set(paras[-edge_paragraphs:])
        counts.update({_normalize_line(p) for p in edges if len(p) <= max_len})
    threshold = max(3, int(len(pages) * min_fraction))
    repeated = {key for key, n in counts.items() if n >= threshold}
    if not repeated:
        return pages
    cleaned = []
    for paras in split:
        n = len(paras)
        keep = [
            p
            for i, p in enumerate(paras)
            if not ((i < edge_paragraphs or i >= n - edge_paragraphs) and _normalize_line(p) in repeated)
        ]
        cleaned.append("\n\n".join(keep))
    return cleaned


def preprocess_pages(raw_pages: list[str]) -> list[str]:
    """Full pipeline: paragraph-level header/footer removal, then per-page cleaning."""
    return [clean_text(t) for t in remove_repeated_headers_footers(raw_pages)]
