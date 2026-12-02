"""PDF loading, metadata extraction and page-level text extraction (PyMuPDF)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf

from rpis.logging_setup import get_logger
from rpis.models import PageContent, PaperMetadata, ParsedPaper
from rpis.preprocessing import clean_text, preprocess_pages

logger = get_logger("pdf")

_BAD_TITLES = re.compile(r"^(untitled|microsoft word|\s*)$|\.(pdf|docx?|tex|dvi)$", re.I)


class PDFProcessingError(Exception):
    """Base error for unreadable or unsupported PDFs."""


class InvalidPDFError(PDFProcessingError):
    """The input is not a valid PDF."""


class EncryptedPDFError(PDFProcessingError):
    """The PDF is password protected."""


def compute_doc_hash(data: bytes) -> str:
    """SHA-256 hex digest of file bytes (basis for duplicate detection)."""
    return hashlib.sha256(data).hexdigest()


def doc_id_from_hash(file_hash: str) -> str:
    """Short, stable document ID derived from the content hash."""
    return file_hash[:16]


def _split_authors(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    parts = re.split(r";|,|\band\b|&", raw)
    return [p.strip() for p in parts if p.strip()]


def _format_pdf_date(raw: str | None) -> str | None:
    """Convert 'D:20240131120000Z' to '2024-01-31'; None if unparseable."""
    m = re.match(r"D:(\d{4})(\d{2})?(\d{2})?", raw or "")
    if not m:
        return None
    return "-".join(g for g in m.groups() if g)


def _title_from_layout(doc: pymupdf.Document) -> str | None:
    """Heuristic: the largest-font text in the top 40% of the first page."""
    try:
        page = doc[0]
        height = page.rect.height
        lines: list[tuple[float, float, str]] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text and line["bbox"][1] < height * 0.4:
                    size = max(s["size"] for s in line["spans"])
                    lines.append((size, line["bbox"][1], text))
        if not lines:
            return None
        top = max(size for size, _, _ in lines)
        title = " ".join(t for size, _, t in sorted(lines, key=lambda x: x[1]) if size >= top - 0.5)
        return clean_text(title) or None
    except Exception:  # layout heuristics must never break ingestion
        logger.warning("title heuristic failed", exc_info=True)
        return None


class PDFProcessor:
    """Parses PDF bytes or files into :class:`ParsedPaper` objects."""

    def __init__(self, min_page_chars: int = 20) -> None:
        self.min_page_chars = min_page_chars

    def process_file(self, path: str | Path) -> ParsedPaper:
        """Parse a PDF from disk."""
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise InvalidPDFError(f"Cannot read '{path.name}': {exc}") from exc
        return self.process_bytes(data, path.name)

    def process_bytes(self, data: bytes, filename: str = "document.pdf") -> ParsedPaper:
        """Parse PDF content. Raises :class:`PDFProcessingError` subclasses on failure."""
        if not data or not data.lstrip()[:1024].startswith(b"%PDF"):
            raise InvalidPDFError(f"'{filename}' is not a valid PDF (missing %PDF header).")
        file_hash = compute_doc_hash(data)
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise InvalidPDFError(f"'{filename}' could not be opened: {exc}") from exc
        with doc:
            if doc.needs_pass:
                raise EncryptedPDFError(f"'{filename}' is password protected.")
            if doc.page_count == 0:
                raise InvalidPDFError(f"'{filename}' has no pages.")
            warnings: list[str] = []
            raw_pages = self._extract_raw_pages(doc, warnings)
            title = self._resolve_title(doc, filename)
            meta = doc.metadata or {}
            cleaned = preprocess_pages(raw_pages)
            pages = [PageContent(i + 1, t if len(t) >= self.min_page_chars else "") for i, t in enumerate(cleaned)]
            empty = [p.page_number for p in pages if p.is_empty]
            if empty:
                warnings.append(f"Pages with no extractable text: {empty}")
            if len(empty) == len(pages):
                warnings.append("No text found in any page; the PDF may be scanned (OCR is not supported).")
            metadata = PaperMetadata(
                doc_id=doc_id_from_hash(file_hash),
                filename=filename,
                title=title,
                authors=_split_authors(meta.get("author")),
                num_pages=len(pages),
                num_empty_pages=len(empty),
                subject=(meta.get("subject") or None),
                keywords=(meta.get("keywords") or None),
                creation_date=_format_pdf_date(meta.get("creationDate")),
            )
        logger.info(
            "parsed pdf",
            extra={"doc_id": metadata.doc_id, "pdf_name": filename, "pages": metadata.num_pages, "empty": len(empty)},
        )
        return ParsedPaper(metadata=metadata, pages=pages, warnings=warnings)

    @staticmethod
    def _extract_raw_pages(doc: pymupdf.Document, warnings: list[str]) -> list[str]:
        """Extract text blocks per page (reading order); failed pages become empty strings."""
        raw: list[str] = []
        for index in range(doc.page_count):
            try:
                blocks = doc[index].get_text("blocks", sort=True)
                raw.append("\n\n".join(b[4] for b in blocks if b[6] == 0 and b[4].strip()))
            except Exception as exc:
                warnings.append(f"Page {index + 1} extraction failed: {exc}")
                logger.warning("page extraction failed", extra={"page": index + 1}, exc_info=True)
                raw.append("")
        return raw

    @staticmethod
    def _resolve_title(doc: pymupdf.Document, filename: str) -> str:
        meta_title = ((doc.metadata or {}).get("title") or "").strip()
        if len(meta_title) >= 5 and not _BAD_TITLES.search(meta_title):
            return meta_title
        return _title_from_layout(doc) or Path(filename).stem
