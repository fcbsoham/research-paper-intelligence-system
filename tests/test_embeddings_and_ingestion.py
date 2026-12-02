import numpy as np
import pytest

from rpis.chunking import PaperChunker
from rpis.embeddings import (
    CachedEmbedder,
    EmbeddingCache,
    ModelLoadError,
    SentenceTransformerEmbedder,
    cache_path_for,
    l2_normalize,
)
from rpis.ingestion import PaperIngestor
from rpis.pdf_processor import InvalidPDFError, PDFProcessor
from rpis.registry import DocumentRegistry
from rpis.vector_store import FaissVectorStore
from tests.conftest import make_pdf
from tests.fakes import HashingEmbedder

TOPIC_A = "Convolutional neural networks learn image filters. Pooling layers reduce spatial resolution. "
TOPIC_B = "Photosynthesis converts sunlight into chemical energy inside chloroplasts. Chlorophyll absorbs light. "


def test_l2_normalize():
    v = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(v[0], [0.6, 0.8]) and np.allclose(v[1], 0)


def test_cache_hits_dedupe_and_persistence(tmp_path):
    inner = HashingEmbedder()
    path = cache_path_for(tmp_path, inner.model_name)
    emb = CachedEmbedder(inner, EmbeddingCache(path))
    first = emb.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert inner.calls == 2 and emb.last_stats == {"hits": 0, "computed": 2}  # in-batch duplicate encoded once
    again = CachedEmbedder(inner, EmbeddingCache(path))  # new object: cache reloaded from disk
    second = again.embed_documents(["gamma", "alpha beta", "new text"])
    assert inner.calls == 3 and again.last_stats == {"hits": 2, "computed": 1}
    assert np.allclose(first[1], second[0]) and np.allclose(first[0], second[1])
    assert again.embed_documents([]).shape == (0, inner.dimension)


def test_cache_file_corruption_is_survivable(tmp_path):
    p = tmp_path / "c.npz"
    p.write_bytes(b"garbage")
    assert len(EmbeddingCache(p)) == 0


def test_cache_path_is_model_specific(tmp_path):
    assert cache_path_for(tmp_path, "a/b") != cache_path_for(tmp_path, "a/c")


def test_model_load_failure_is_reported(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def boom(name, *a, **k):
        if name == "sentence_transformers":
            raise ImportError("no module")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", boom)
    with pytest.raises(ModelLoadError, match="not installed"):
        SentenceTransformerEmbedder().embed_query("x")


def test_unloadable_model_wrapped(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("sentence_transformers")

    def bad(*a, **k):
        raise OSError("offline")

    setattr(fake, "SentenceTransformer", bad)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    with pytest.raises(ModelLoadError, match="offline"):
        SentenceTransformerEmbedder("nonexistent/model").embed_documents(["x"])


@pytest.fixture
def ingestor(tmp_path):
    emb = CachedEmbedder(HashingEmbedder(), EmbeddingCache(tmp_path / "cache.npz"))
    store = FaissVectorStore.load_or_create(tmp_path, emb.dimension, emb.model_name)
    return PaperIngestor(
        PDFProcessor(), PaperChunker(400, 60), emb, store, DocumentRegistry(tmp_path / "registry.json"), tmp_path
    )


def pdf_for(topic, title):
    return make_pdf([topic * 6, topic * 6], title=title)


def test_ingest_and_retrieve_relevant_paper(ingestor):
    a = ingestor.ingest_bytes(pdf_for(TOPIC_A, "CNN Paper"), "a.pdf")
    b = ingestor.ingest_bytes(pdf_for(TOPIC_B, "Plant Paper"), "b.pdf")
    assert a.status == b.status == "added" and a.num_chunks > 0
    emb = ingestor.embedder
    top = ingestor.store.search(emb.embed_query("How does chlorophyll absorb light?"), k=3)
    assert top and all(r.doc_id == b.metadata.doc_id for r in top)
    assert top[0].metadata["title"] == "Plant Paper" and top[0].metadata["page_start"] in (1, 2)
    only_a = ingestor.store.search(emb.embed_query("chlorophyll"), k=3, doc_ids=[a.metadata.doc_id])
    assert all(r.doc_id == a.metadata.doc_id for r in only_a)


def test_duplicate_is_skipped_without_reembedding(ingestor):
    data = pdf_for(TOPIC_A, "CNN Paper")
    first = ingestor.ingest_bytes(data, "a.pdf")
    calls = ingestor.embedder.inner.calls
    second = ingestor.ingest_bytes(data, "renamed.pdf")
    assert second.status == "duplicate" and ingestor.embedder.inner.calls == calls
    assert len(ingestor.store) == first.num_chunks


def test_reingest_after_removal_uses_embedding_cache(ingestor):
    data = pdf_for(TOPIC_A, "CNN Paper")
    r = ingestor.ingest_bytes(data, "a.pdf")
    calls = ingestor.embedder.inner.calls
    assert ingestor.remove(r.metadata.doc_id) and len(ingestor.store) == 0
    assert ingestor.ingest_bytes(data, "a.pdf").status == "added"
    assert ingestor.embedder.inner.calls == calls  # all chunks served from cache


def test_state_persists_across_restart(ingestor, tmp_path):
    ingestor.ingest_bytes(pdf_for(TOPIC_A, "CNN Paper"), "a.pdf")
    store = FaissVectorStore.load(tmp_path, expected_model=ingestor.embedder.model_name)
    assert len(store) == len(ingestor.store)
    assert len(DocumentRegistry(tmp_path / "registry.json").list()) == 1


def test_blank_and_invalid_pdfs(ingestor):
    assert ingestor.ingest_bytes(make_pdf([None, None]), "blank.pdf").status == "no_text"
    with pytest.raises(InvalidPDFError):
        ingestor.ingest_bytes(b"not a pdf", "x.pdf")
    assert len(ingestor.store) == 0 and ingestor.registry.list() == []


def test_embedding_failure_leaves_no_partial_state(ingestor):
    def fail(texts):
        raise RuntimeError("model crashed")

    ingestor.embedder = type("E", (), {"embed_documents": staticmethod(fail)})()
    with pytest.raises(RuntimeError):
        ingestor.ingest_bytes(pdf_for(TOPIC_A, "CNN Paper"), "a.pdf")
    assert len(ingestor.store) == 0 and ingestor.registry.list() == []


def test_registry_failure_rolls_back_store(ingestor, monkeypatch):
    monkeypatch.setattr(ingestor.registry, "add", lambda m: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        ingestor.ingest_bytes(pdf_for(TOPIC_A, "CNN Paper"), "a.pdf")
    assert len(ingestor.store) == 0
    assert len(FaissVectorStore.load(ingestor.index_dir)) == 0  # disk rolled back too


def test_remove_unknown_document(ingestor):
    assert ingestor.remove("does-not-exist") is False
