"""FAISS-backed vector store with metadata, persistence and per-document add/remove."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import faiss
import numpy as np
from langchain_core.documents import Document

from rpis.embeddings import l2_normalize
from rpis.logging_setup import get_logger

logger = get_logger("vectorstore")

INDEX_FILE = "faiss.index"
META_FILE = "chunks.json"
SCHEMA_VERSION = 1


class VectorStoreError(RuntimeError):
    """Base class for vector store problems."""


class IndexCorruptError(VectorStoreError):
    """Persisted index and metadata are inconsistent or unreadable."""


class ModelMismatchError(VectorStoreError):
    """Index was built with a different embedding model or dimension."""


class DuplicateDocumentError(VectorStoreError):
    """The document is already indexed."""


@dataclass
class SearchResult:
    """One retrieved chunk. ``score`` is cosine similarity in [-1, 1]."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class FaissVectorStore:
    """Cosine-similarity store: ``IndexIDMap2(IndexFlatIP)`` over L2-normalized vectors.

    Exact (flat) search is used on purpose: at paper-collection scale (<1e5 chunks)
    it is fast on CPU and gives exact results, which keeps evaluation meaningful.
    """

    def __init__(self, dimension: int, model_name: str) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        self._chunks: dict[int, dict[str, Any]] = {}  # faiss id -> {chunk_id, doc_id, text, metadata}
        self._doc_ids: dict[str, list[int]] = {}
        self._next_id = 0

    # ---- inspection -------------------------------------------------------
    def __len__(self) -> int:
        return self._index.ntotal

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self._doc_ids

    def list_documents(self) -> dict[str, int]:
        """Mapping doc_id -> number of indexed chunks."""
        return {d: len(ids) for d, ids in self._doc_ids.items()}

    # ---- mutation ---------------------------------------------------------
    def add_document(self, doc_id: str, chunks: Sequence[Document], vectors: np.ndarray) -> int:
        """Add all chunks of one document atomically (all or nothing). Returns chunk count."""
        if self.has_document(doc_id):
            raise DuplicateDocumentError(f"Document {doc_id} is already indexed.")
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(chunks) == 0:
            raise VectorStoreError("No chunks to index.")
        if vectors.shape != (len(chunks), self.dimension):
            raise VectorStoreError(f"Expected vectors of shape {(len(chunks), self.dimension)}, got {vectors.shape}.")
        if not np.isfinite(vectors).all():
            raise VectorStoreError("Vectors contain NaN or infinite values.")
        vectors = np.ascontiguousarray(l2_normalize(vectors))
        ids = np.arange(self._next_id, self._next_id + len(chunks), dtype=np.int64)
        self._index.add_with_ids(vectors, ids)
        for fid, chunk in zip(ids.tolist(), chunks):
            self._chunks[fid] = {
                "chunk_id": chunk.metadata.get("chunk_id", f"{doc_id}:{fid}"),
                "doc_id": doc_id,
                "text": chunk.page_content,
                "metadata": dict(chunk.metadata),
            }
        self._doc_ids[doc_id] = ids.tolist()
        self._next_id += len(chunks)
        logger.info("document indexed", extra={"doc_id": doc_id, "chunks": len(chunks)})
        return len(chunks)

    def remove_document(self, doc_id: str) -> int:
        """Remove every chunk of a document. Returns number removed (0 if unknown)."""
        ids = self._doc_ids.pop(doc_id, None)
        if not ids:
            return 0
        self._index.remove_ids(np.array(ids, dtype=np.int64))
        for fid in ids:
            self._chunks.pop(fid, None)
        logger.info("document removed", extra={"doc_id": doc_id, "chunks": len(ids)})
        return len(ids)

    # ---- search -----------------------------------------------------------
    def search(
        self, query_vector: np.ndarray, k: int = 5, doc_ids: Iterable[str] | None = None, min_score: float | None = None
    ) -> list[SearchResult]:
        """Top-k chunks by cosine similarity, optionally restricted to ``doc_ids`` and thresholded."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if len(self) == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise VectorStoreError(f"Query dimension {q.shape[1]} != index dimension {self.dimension}.")
        q = np.ascontiguousarray(l2_normalize(q))
        params = None
        if doc_ids is not None:
            allowed = [i for d in set(doc_ids) for i in self._doc_ids.get(d, [])]
            if not allowed:
                return []
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(np.array(allowed, dtype=np.int64))
        scores, ids = self._index.search(q, min(k, len(self)), params=params)
        results = []
        for score, fid in zip(scores[0].tolist(), ids[0].tolist()):
            if fid < 0:
                continue  # fewer than k matches available
            if min_score is not None and score < min_score:
                continue
            c = self._chunks[fid]
            results.append(SearchResult(c["chunk_id"], c["doc_id"], c["text"], float(score), c["metadata"]))
        return results

    # ---- persistence ------------------------------------------------------
    def save(self, directory: Path) -> None:
        """Atomically persist index + metadata (temp file then rename)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": SCHEMA_VERSION,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "next_id": self._next_id,
            "chunks": {str(k): v for k, v in self._chunks.items()},
        }
        self._atomic(directory / INDEX_FILE, lambda p: faiss.write_index(self._index, p))
        self._atomic(directory / META_FILE, lambda p: Path(p).write_text(json.dumps(meta), encoding="utf-8"))

    @staticmethod
    def _atomic(target: Path, writer) -> None:
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        os.close(fd)
        try:
            writer(tmp)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    @classmethod
    def load(
        cls, directory: Path, expected_model: str | None = None, expected_dimension: int | None = None
    ) -> "FaissVectorStore":
        """Load a saved store; validates schema, model/dimension and index/metadata consistency."""
        directory = Path(directory)
        try:
            meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
            index = faiss.read_index(str(directory / INDEX_FILE))
        except Exception as exc:
            raise IndexCorruptError(f"Cannot read index in {directory}: {exc}") from exc
        if meta.get("schema") != SCHEMA_VERSION:
            raise IndexCorruptError(f"Unsupported index schema {meta.get('schema')}.")
        if expected_model and meta["model_name"] != expected_model:
            raise ModelMismatchError(
                f"Index was built with '{meta['model_name']}' but '{expected_model}' is configured. "
                "Rebuild the index or switch the model back."
            )
        if expected_dimension and meta["dimension"] != expected_dimension:
            raise ModelMismatchError(f"Index dimension {meta['dimension']} != {expected_dimension}.")
        store = cls(meta["dimension"], meta["model_name"])
        store._index = index
        store._chunks = {int(k): v for k, v in meta["chunks"].items()}
        store._next_id = meta["next_id"]
        for fid, c in store._chunks.items():
            store._doc_ids.setdefault(c["doc_id"], []).append(fid)
        if index.ntotal != len(store._chunks):
            raise IndexCorruptError(f"Index has {index.ntotal} vectors but metadata has {len(store._chunks)} chunks.")
        return store

    @classmethod
    def load_or_create(cls, directory: Path, dimension: int, model_name: str) -> "FaissVectorStore":
        """Load an existing store (validating the model) or create an empty one."""
        if (Path(directory) / INDEX_FILE).exists():
            return cls.load(directory, expected_model=model_name, expected_dimension=dimension)
        return cls(dimension, model_name)
