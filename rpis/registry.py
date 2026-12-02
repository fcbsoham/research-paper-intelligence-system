"""Persistent registry of ingested documents; enables duplicate detection."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from rpis.models import PaperMetadata


class DocumentRegistry:
    """JSON-backed map of ``doc_id`` -> metadata (+ content hash)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._docs: dict[str, dict] = {}
        if self.path.exists():
            try:
                self._docs = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise RuntimeError(f"Corrupt document registry at {self.path}: {exc}") from exc

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def add(self, metadata: PaperMetadata) -> bool:
        """Register a document. Returns False (no change) if it is a duplicate."""
        if metadata.doc_id in self._docs:
            return False
        self._docs[metadata.doc_id] = metadata.to_dict()
        self._save()
        return True

    def remove(self, doc_id: str) -> bool:
        if self._docs.pop(doc_id, None) is None:
            return False
        self._save()
        return True

    def get(self, doc_id: str) -> PaperMetadata | None:
        data = self._docs.get(doc_id)
        return PaperMetadata(**data) if data else None

    def list(self) -> list[PaperMetadata]:
        return [PaperMetadata(**d) for d in self._docs.values()]

    def _save(self) -> None:
        """Atomic write: temp file then rename, so a crash cannot corrupt the registry."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self._docs, fh, indent=2)
        os.replace(tmp, self.path)
