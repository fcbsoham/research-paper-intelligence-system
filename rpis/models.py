"""Plain data containers shared across modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PaperMetadata:
    """Document-level metadata extracted from a PDF."""

    doc_id: str
    filename: str
    title: str
    authors: list[str] = field(default_factory=list)
    num_pages: int = 0
    num_empty_pages: int = 0
    subject: str | None = None
    keywords: str | None = None
    creation_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageContent:
    """Cleaned text of one page. ``page_number`` is 1-based."""

    page_number: int
    text: str

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class ParsedPaper:
    """A fully parsed paper: metadata plus per-page text."""

    metadata: PaperMetadata
    pages: list[PageContent]
    warnings: list[str] = field(default_factory=list)
