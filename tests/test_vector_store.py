import numpy as np
import pytest
from langchain_core.documents import Document

from rpis.vector_store import (
    DuplicateDocumentError,
    FaissVectorStore,
    IndexCorruptError,
    ModelMismatchError,
    VectorStoreError,
)

DIM = 16


def make_docs(doc_id, n):
    return [
        Document(
            page_content=f"{doc_id} chunk {i}",
            metadata={"chunk_id": f"{doc_id}:{i}", "doc_id": doc_id, "page_start": i + 1},
        )
        for i in range(n)
    ]


@pytest.fixture
def populated():
    rng = np.random.default_rng(0)
    store = FaissVectorStore(DIM, "m")
    vecs = {d: rng.normal(size=(n, DIM)).astype(np.float32) for d, n in [("a", 6), ("b", 4), ("c", 5)]}
    for d, v in vecs.items():
        store.add_document(d, make_docs(d, len(v)), v)
    return store, vecs


def test_search_matches_bruteforce_cosine(populated):
    store, vecs = populated
    allv = np.vstack(list(vecs.values()))
    allv /= np.linalg.norm(allv, axis=1, keepdims=True)
    q = np.random.default_rng(1).normal(size=DIM).astype(np.float32)
    expected = np.argsort(-(allv @ (q / np.linalg.norm(q))))[:5]
    labels = [f"{d}:{i}" for d, v in vecs.items() for i in range(len(v))]
    got = [r.chunk_id for r in store.search(q, k=5)]
    assert got == [labels[i] for i in expected]


def test_scores_descending_and_in_range(populated):
    store, _ = populated
    scores = [r.score for r in store.search(np.ones(DIM), k=8)]
    assert scores == sorted(scores, reverse=True) and all(-1.001 <= s <= 1.001 for s in scores)


def test_document_filter(populated):
    store, _ = populated
    res = store.search(np.ones(DIM), k=20, doc_ids=["b"])
    assert len(res) == 4 and {r.doc_id for r in res} == {"b"}
    assert store.search(np.ones(DIM), k=3, doc_ids=["nope"]) == []
    assert len(store.search(np.ones(DIM), k=3, doc_ids=["a", "c"])) == 3


def test_k_larger_than_index_and_min_score(populated):
    store, _ = populated
    assert len(store.search(np.ones(DIM), k=100)) == 15
    assert store.search(np.ones(DIM), k=5, min_score=1.01) == []


def test_remove_document_is_clean(populated):
    store, _ = populated
    assert store.remove_document("b") == 4 and store.remove_document("b") == 0
    assert len(store) == 11 and not store.has_document("b")
    assert all(r.doc_id != "b" for r in store.search(np.ones(DIM), k=50))
    store.add_document("b", make_docs("b", 2), np.ones((2, DIM)))  # re-adding after removal works
    assert store.list_documents()["b"] == 2


def test_duplicate_and_bad_input_rejected(populated):
    store, _ = populated
    with pytest.raises(DuplicateDocumentError):
        store.add_document("a", make_docs("a", 1), np.ones((1, DIM)))
    with pytest.raises(VectorStoreError):
        store.add_document("z", make_docs("z", 2), np.ones((3, DIM)))
    with pytest.raises(VectorStoreError):
        store.add_document("z", make_docs("z", 1), np.full((1, DIM), np.nan))
    with pytest.raises(VectorStoreError):
        store.search(np.ones(DIM + 1))
    assert len(store) == 15  # failed adds left no trace


def test_empty_store_returns_nothing():
    assert FaissVectorStore(DIM, "m").search(np.ones(DIM)) == []


def test_save_load_roundtrip(populated, tmp_path):
    store, _ = populated
    store.remove_document("c")
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path, expected_model="m", expected_dimension=DIM)
    q = np.arange(DIM, dtype=np.float32)
    a, b = store.search(q, k=5), loaded.search(q, k=5)
    assert [(r.chunk_id, round(r.score, 5)) for r in a] == [(r.chunk_id, round(r.score, 5)) for r in b]
    assert loaded.list_documents() == {"a": 6, "b": 4}
    assert a[0].metadata["page_start"] >= 1
    loaded.add_document("n", make_docs("n", 1), np.ones((1, DIM)))  # ids keep increasing, no collision
    assert len(loaded) == 11


def test_load_rejects_model_mismatch_and_corruption(populated, tmp_path):
    store, _ = populated
    store.save(tmp_path)
    with pytest.raises(ModelMismatchError):
        FaissVectorStore.load(tmp_path, expected_model="other")
    with pytest.raises(ModelMismatchError):
        FaissVectorStore.load(tmp_path, expected_dimension=99)
    (tmp_path / "chunks.json").write_text("{not json")
    with pytest.raises(IndexCorruptError):
        FaissVectorStore.load(tmp_path)
    with pytest.raises(IndexCorruptError):
        FaissVectorStore.load(tmp_path / "missing")


def test_inconsistent_index_and_metadata_detected(populated, tmp_path):
    import json

    store, _ = populated
    store.save(tmp_path)
    meta = json.loads((tmp_path / "chunks.json").read_text())
    meta["chunks"].pop(next(iter(meta["chunks"])))
    (tmp_path / "chunks.json").write_text(json.dumps(meta))
    with pytest.raises(IndexCorruptError):
        FaissVectorStore.load(tmp_path)


def test_load_or_create(tmp_path):
    s = FaissVectorStore.load_or_create(tmp_path, DIM, "m")
    assert len(s) == 0
    s.add_document("a", make_docs("a", 1), np.ones((1, DIM)))
    s.save(tmp_path)
    assert len(FaissVectorStore.load_or_create(tmp_path, DIM, "m")) == 1
