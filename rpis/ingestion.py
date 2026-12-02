"""Ingestion service: PDF -> chunks -> embeddings -> FAISS, with duplicate detection and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rpis.chunking import PaperChunker
from rpis.embeddings import Embedder
from rpis.logging_setup import get_logger
from rpis.models import PaperMetadata
from rpis.pdf_processor import PDFProcessor
from rpis.registry import DocumentRegistry
from rpis.vector_store import FaissVectorStore

logger = get_logger("ingestion")


@dataclass
class IngestResult:
    status: str  # "added" | "duplicate" | "no_text"
    metadata: PaperMetadata
    num_chunks: int = 0
    warnings: list[str] = field(default_factory=list)


class PaperIngestor:
    """Coordinates processor, chunker, embedder, vector store and registry."""

    def __init__(
        self,
        processor: PDFProcessor,
        chunker: PaperChunker,
        embedder: Embedder,
        store: FaissVectorStore,
        registry: DocumentRegistry,
        index_dir: Path,
    ) -> None:
        self.processor, self.chunker, self.embedder = processor, chunker, embedder
        self.store, self.registry, self.index_dir = store, registry, Path(index_dir)

    def ingest_bytes(self, data: bytes, filename: str) -> IngestResult:
        """Index one PDF. Raises PDFProcessingError for unreadable files; skips duplicates."""
        paper = self.processor.process_bytes(data, filename)
        meta = paper.metadata
        if self.registry.contains(meta.doc_id) or self.store.has_document(meta.doc_id):
            return IngestResult("duplicate", meta, warnings=paper.warnings)
        chunks = self.chunker.chunk(paper)
        if not chunks:
            return IngestResult("no_text", meta, warnings=paper.warnings)
        vectors = self.embedder.embed_documents([c.page_content for c in chunks])  # may raise; nothing mutated yet
        self.store.add_document(meta.doc_id, chunks, vectors)
        try:
            self.store.save(self.index_dir)
            self.registry.add(meta)
        except Exception:
            self.store.remove_document(meta.doc_id)  # roll back memory, then disk
            try:
                self.store.save(self.index_dir)
            except Exception:
                logger.error(
                    "rollback save failed; index on disk may contain orphaned chunks",
                    extra={"doc_id": meta.doc_id},
                    exc_info=True,
                )
            raise
        return IngestResult("added", meta, len(chunks), paper.warnings)

    def ingest_file(self, path: str | Path) -> IngestResult:
        path = Path(path)
        return self.ingest_bytes(path.read_bytes(), path.name)

    def remove(self, doc_id: str) -> bool:
        """Remove a document from the index and registry. Returns False if unknown."""
        removed = self.store.remove_document(doc_id)
        known = self.registry.remove(doc_id)
        if removed:
            self.store.save(self.index_dir)
        return bool(removed or known)
