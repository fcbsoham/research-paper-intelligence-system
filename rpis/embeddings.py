"""Dense embedding generation (Sentence Transformers) with a persistent chunk-level cache."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from rpis.logging_setup import get_logger

logger = get_logger("embeddings")


class ModelLoadError(RuntimeError):
    """The embedding model could not be loaded (missing package, no network, bad name)."""


class Embedder(Protocol):
    """Interface every embedder implements. Outputs are float32 and L2-normalized."""

    model_name: str

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (zero vectors stay zero)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model; loaded lazily on first use, CPU by default."""

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32, device: str = "cpu"
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("loading embedding model", extra={"model": self.model_name})
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except ImportError as exc:
                raise ModelLoadError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            except Exception as exc:  # network errors, unknown model id, corrupt cache...
                raise ModelLoadError(
                    f"Could not load embedding model '{self.model_name}': {exc}. "
                    "Check your internet connection (first run downloads the model) and the model name."
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return l2_normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class EmbeddingCache:
    """Disk cache mapping sha256(model + text) -> vector, so unchanged chunks are never re-embedded."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._vectors: dict[str, np.ndarray] = {}
        if self.path.exists():
            try:
                with np.load(self.path, allow_pickle=False) as data:
                    self._vectors = dict(zip(data["keys"].tolist(), data["vectors"]))
            except Exception:
                logger.warning("embedding cache unreadable; starting empty", extra={"path": str(path)})

    def __len__(self) -> int:
        return len(self._vectors)

    def get(self, key: str) -> np.ndarray | None:
        return self._vectors.get(key)

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        if not items:
            return
        self._vectors.update(items)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".npz")
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                keys=np.array(list(self._vectors)),
                vectors=np.stack(list(self._vectors.values())).astype(np.float32),
            )
        os.replace(tmp, self.path)


class CachedEmbedder:
    """Embedder decorator that consults an :class:`EmbeddingCache` before encoding."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self.inner = inner
        self.cache = cache
        self.model_name = inner.model_name
        self.last_stats = {"hits": 0, "computed": 0}

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\x00{text}".encode("utf-8")).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        out: list[np.ndarray | None] = [self.cache.get(k) for k in keys]
        missing = {}  # dedupe identical texts within the batch
        for i, (k, v) in enumerate(zip(keys, out)):
            if v is None:
                missing.setdefault(k, texts[i])
        new: dict[str, np.ndarray] = {}
        if missing:
            vecs = self.inner.embed_documents(list(missing.values()))
            new = dict(zip(missing, vecs))
            self.cache.put_many(new)
        self.last_stats = {"hits": sum(v is not None for v in out), "computed": len(new)}
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([v if v is not None else new[k] for k, v in zip(keys, out)]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)  # queries are one-off; not cached


def cache_path_for(index_dir: Path, model_name: str) -> Path:
    """Per-model cache file so switching models never mixes vector spaces."""
    return Path(index_dir) / f"embedding_cache_{re.sub(r'[^A-Za-z0-9]+', '_', model_name)}.npz"
