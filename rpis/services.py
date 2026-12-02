"""Application wiring (no UI code): builds and connects every component."""

from __future__ import annotations

import shutil
from dataclasses import dataclass

from rpis.chunking import PaperChunker
from rpis.config import Settings
from rpis.embeddings import CachedEmbedder, Embedder, EmbeddingCache, SentenceTransformerEmbedder, cache_path_for
from rpis.ingestion import IngestResult, PaperIngestor
from rpis.llm import LLMClient, LLMError, create_llm
from rpis.logging_setup import get_logger
from rpis.pdf_processor import PDFProcessingError, PDFProcessor
from rpis.rag_pipeline import RAGPipeline
from rpis.registry import DocumentRegistry
from rpis.retriever import Retriever
from rpis.vector_store import FaissVectorStore

logger = get_logger("services")


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    store: FaissVectorStore
    registry: DocumentRegistry
    ingestor: PaperIngestor
    retriever: Retriever
    llm: LLMClient | None
    llm_error: str | None

    def pipeline(self) -> RAGPipeline | None:
        """A RAG pipeline, or None when no LLM is available (library features still work)."""
        return RAGPipeline(self.retriever, self.llm) if self.llm else None


def build_services(settings: Settings, embedder: Embedder | None = None, llm: LLMClient | None = None) -> Services:
    """Wire the application. Raises ModelLoadError, ModelMismatchError or IndexCorruptError on startup
    problems; a missing/invalid LLM configuration is NOT fatal (reported via ``llm_error``)."""
    settings.ensure_dirs()
    if embedder is None:
        base = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_batch_size)
        embedder = CachedEmbedder(base, EmbeddingCache(cache_path_for(settings.index_dir, settings.embedding_model)))
    store = FaissVectorStore.load_or_create(settings.index_dir, embedder.dimension, embedder.model_name)
    registry = DocumentRegistry(settings.index_dir / "registry.json")
    ingestor = PaperIngestor(
        PDFProcessor(),
        PaperChunker(settings.chunk_size, settings.chunk_overlap),
        embedder,
        store,
        registry,
        settings.index_dir,
    )
    llm_error = None
    if llm is None:
        try:
            llm = create_llm(settings)
        except LLMError as exc:
            llm_error = str(exc)
    return Services(settings, embedder, store, registry, ingestor, Retriever(embedder, store), llm, llm_error)


@dataclass
class UploadOutcome:
    filename: str
    status: str  # added | duplicate | no_text | error
    message: str
    result: IngestResult | None = None


def process_uploads(services: Services, files: list[tuple[str, bytes]]) -> list[UploadOutcome]:
    """Ingest several PDFs; one bad file never blocks the others."""
    outcomes = []
    for name, data in files:
        try:
            r = services.ingestor.ingest_bytes(data, name)
        except PDFProcessingError as exc:
            outcomes.append(UploadOutcome(name, "error", str(exc)))
            continue
        except Exception as exc:
            logger.error("ingestion failed", extra={"pdf_name": name}, exc_info=True)
            outcomes.append(UploadOutcome(name, "error", f"Unexpected error while indexing '{name}': {exc}"))
            continue
        msg = {
            "added": f"Indexed '{r.metadata.title}' ({r.metadata.num_pages} pages, {r.num_chunks} chunks).",
            "duplicate": f"'{name}' is already in the library; skipped.",
            "no_text": f"'{name}' has no extractable text (scanned PDF?); not indexed.",
        }[r.status]
        outcomes.append(UploadOutcome(name, r.status, msg, r))
    return outcomes


def reset_index(settings: Settings) -> None:
    """Delete the persisted index, registry and embedding caches (uploaded PDFs are untouched)."""
    if settings.index_dir.exists():
        shutil.rmtree(settings.index_dir)
    settings.ensure_dirs()
