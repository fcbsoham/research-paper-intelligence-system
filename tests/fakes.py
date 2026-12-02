"""Deterministic test embedder (bag-of-words hashing). Tests only; never used by the app."""

import hashlib
import re

import numpy as np

from rpis.embeddings import l2_normalize


class HashingEmbedder:
    model_name = "test/hashing-embedder"

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim
        self.calls = 0  # number of texts actually encoded

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts):
        self.calls += len(texts)
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self._dim] += 1.0
        return l2_normalize(out)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class ScriptedLLM:
    """Returns queued replies (or raises queued exceptions) and records every call. Tests only."""

    model_name = "test/scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def generate(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0) if self.replies else "default answer [1]"
        if isinstance(reply, Exception):
            raise reply
        return reply


class OracleEmbedder(HashingEmbedder):
    """Cheating embedder for validating the evaluation harness (upper bound). Tests only.

    Answerable questions embed as their evidence phrase; anything else embeds orthogonally to all chunks.
    """

    model_name = "test/oracle-embedder"

    def __init__(self, dataset) -> None:
        super().__init__(dim=257)  # last dimension is never used by documents
        from rpis.evaluation import normalize

        self.evidence = {normalize(q.question): " ".join(q.evidence) for q in dataset.questions if q.answerable}
        self._norm = normalize

    def embed_query(self, text):
        import numpy as np

        ev = self.evidence.get(self._norm(text))
        if ev is None:
            v = np.zeros(self._dim, dtype=np.float32)
            v[-1] = 1.0
            return v
        v = super().embed_documents([ev])[0]
        v[-1] = 0.0
        return v

    def embed_documents(self, texts):
        out = super().embed_documents(texts)
        out[:, -1] = 0.0
        return out


class FirstPassageLLM:
    """Answers with the first sentence of passage [1] (faithful by construction). Tests only."""

    model_name = "test/first-passage"

    def __init__(self):
        self.calls = 0

    def generate(self, messages):
        import re

        self.calls += 1
        user = messages[-1]["content"]
        match = re.search(r"\[1\] \(Paper:[^\n]*\)\n(.*?)(\n\n\[2\]|\n\nQuestion:)", user, re.S)
        body = match.group(1) if match else ""
        return re.split(r"(?<=[.!?])\s+", body.strip())[0] + " [1]"


class HallucinatingLLM:
    model_name = "test/hallucinator"

    def generate(self, messages):
        return "Quantum entanglement enables teleportation of voltage across galaxies [1]."
