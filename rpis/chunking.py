"""Page-aware chunking that preserves doc IDs and page numbers for citations."""

from __future__ import annotations

from bisect import bisect_right

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rpis.models import ParsedPaper

_PAGE_JOIN = "\n\n"


class PaperChunker:
    """Splits a paper into overlapping chunks.

    Pages are joined into one stream so that passages spanning a page break are
    not cut, then split on paragraph > line > sentence > word boundaries. Each
    chunk records ``page_start``/``page_end`` computed from character offsets.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150, min_chunk_chars: int = 50) -> None:
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.min_chunk_chars = min_chunk_chars
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
            add_start_index=True,
        )

    def chunk(self, paper: ParsedPaper) -> list[Document]:
        """Return LangChain Documents with citation metadata; [] if the paper has no text."""
        parts: list[str] = []
        starts: list[int] = []  # char offset where each non-empty page begins
        page_numbers: list[int] = []
        offset = 0
        for page in paper.pages:
            if page.is_empty:
                continue
            starts.append(offset)
            page_numbers.append(page.page_number)
            parts.append(page.text)
            offset += len(page.text) + len(_PAGE_JOIN)
        if not parts:
            return []
        full_text = _PAGE_JOIN.join(parts)

        def page_at(pos: int) -> int:
            return page_numbers[max(bisect_right(starts, pos) - 1, 0)]

        meta = paper.metadata
        chunks: list[Document] = []
        for split in self._splitter.create_documents([full_text]):
            text = split.page_content.strip()
            if len(text) < self.min_chunk_chars:
                continue
            start = split.metadata["start_index"]
            index = len(chunks)
            chunks.append(
                Document(
                    page_content=text,
                    metadata={
                        "chunk_id": f"{meta.doc_id}:{index}",
                        "doc_id": meta.doc_id,
                        "title": meta.title,
                        "filename": meta.filename,
                        "chunk_index": index,
                        "page_start": page_at(start),
                        "page_end": page_at(start + max(len(split.page_content) - 1, 0)),
                    },
                )
            )
        return chunks
