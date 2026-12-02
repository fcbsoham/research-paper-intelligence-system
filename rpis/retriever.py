"""Retrieval: embed the query, search FAISS, rank passages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from rpis.embeddings import Embedder
from rpis.logging_setup import get_logger
from rpis.vector_store import FaissVectorStore, SearchResult

logger = get_logger("retriever")
_WORD = re.compile(r"[a-z0-9]{3,}")


@dataclass
class RetrievedPassage:
    """A ranked passage. ``rank`` is 1-based; ``score`` is the final ranking score."""

    rank: int
    result: SearchResult
    dense_score: float
    score: float


def _lexical_overlap(query: str, text: str) -> float:
    """Fraction of distinct query terms (>=3 chars) present in the text, in [0, 1]."""
    q = set(_WORD.findall(query.lower()))
    return len(q & set(_WORD.findall(text.lower()))) / len(q) if q else 0.0


class Retriever:
    """Dense retrieval with optional lexical re-ranking.

    ``final = dense_cosine + lexical_weight * query_term_overlap``. The default weight is 0
    (pure dense ranking); the Phase 6 evaluation measures whether a non-zero weight helps.
    Over-fetches ``k * overfetch`` candidates so re-ranking can promote lower-ranked hits.
    """

    def __init__(
        self, embedder: Embedder, store: FaissVectorStore, lexical_weight: float = 0.0, overfetch: int = 3
    ) -> None:
        if lexical_weight < 0:
            raise ValueError("lexical_weight must be >= 0")
        self.embedder, self.store = embedder, store
        self.lexical_weight, self.overfetch = lexical_weight, max(1, overfetch)

    def retrieve(
        self, query: str, k: int = 5, doc_ids: Iterable[str] | None = None, min_score: float | None = None
    ) -> list[RetrievedPassage]:
        """Return up to k passages (dense cosine >= min_score), best first. Empty list if none qualify."""
        query = query.strip()
        if not query:
            return []
        doc_ids = list(doc_ids) if doc_ids is not None else None
        qvec = self.embedder.embed_query(query)
        n = k * self.overfetch if self.lexical_weight > 0 else k
        hits = self.store.search(qvec, k=n, doc_ids=doc_ids, min_score=min_score)
        scored = [(h, h.score + self.lexical_weight * _lexical_overlap(query, h.text)) for h in hits]
        scored.sort(key=lambda x: x[1], reverse=True)
        out = [RetrievedPassage(i + 1, h, h.score, s) for i, (h, s) in enumerate(scored[:k])]
        logger.info(
            "retrieved", extra={"k": k, "returned": len(out), "top": round(out[0].dense_score, 3) if out else None}
        )
        return out
