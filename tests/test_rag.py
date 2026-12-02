import sys
import types

import pytest

from rpis.chunking import PaperChunker
from rpis.config import Settings
from rpis.embeddings import CachedEmbedder, EmbeddingCache
from rpis.ingestion import PaperIngestor
from rpis.llm import HFInferenceClient, LLMError, MissingCredentialsError, create_llm
from rpis.pdf_processor import PDFProcessor
from rpis.rag_pipeline import NO_EVIDENCE, NO_EVIDENCE_MESSAGE, Citation, RAGPipeline, build_context
from rpis.registry import DocumentRegistry
from rpis.retriever import Retriever
from rpis.vector_store import FaissVectorStore
from tests.conftest import make_pdf
from tests.fakes import HashingEmbedder, ScriptedLLM

CNN = "Convolutional neural networks learn image filters. Pooling layers reduce spatial resolution. "
PLANT = "Photosynthesis converts sunlight into chemical energy inside chloroplasts. Chlorophyll absorbs light. "


@pytest.fixture
def env(tmp_path):
    emb = CachedEmbedder(HashingEmbedder(), EmbeddingCache(tmp_path / "c.npz"))
    store = FaissVectorStore(emb.dimension, emb.model_name)
    ing = PaperIngestor(
        PDFProcessor(), PaperChunker(400, 60), emb, store, DocumentRegistry(tmp_path / "r.json"), tmp_path
    )
    ids = {}
    for name, text in [("cnn", CNN), ("plant", PLANT)]:
        ids[name] = ing.ingest_bytes(
            make_pdf([text * 6, text * 6], title=f"{name} paper"), f"{name}.pdf"
        ).metadata.doc_id
    return emb, store, ids


def pipeline(env, llm, **kw):
    emb, store, _ = env
    return RAGPipeline(Retriever(emb, store, **kw.pop("retriever_kw", {})), llm, **kw)


# ---- retriever -------------------------------------------------------------
def test_retriever_ranks_and_filters(env):
    emb, store, ids = env
    r = Retriever(emb, store)
    out = r.retrieve("chlorophyll absorbs light", k=3)
    assert [p.rank for p in out] == [1, 2, 3] and out[0].result.doc_id == ids["plant"]
    assert out[0].score >= out[1].score
    assert all(p.result.doc_id == ids["cnn"] for p in r.retrieve("chlorophyll", k=3, doc_ids=[ids["cnn"]]))
    assert r.retrieve("   ") == [] and r.retrieve("zzzz qqqq", k=3, min_score=0.9) == []


def test_lexical_rerank_can_reorder(env):
    from rpis.vector_store import SearchResult

    emb, store, _ = env
    hits = [
        SearchResult("x:0", "x", "unrelated words only", 0.50),
        SearchResult("x:1", "x", "pooling layers resolution", 0.45),
    ]
    seen = {}

    def fake_search(vec, k, doc_ids=None, min_score=None):
        seen["k"] = k
        return hits

    store.search = fake_search
    q = "pooling layers resolution"
    assert [p.result.chunk_id for p in Retriever(emb, store, lexical_weight=0.0).retrieve(q, k=2)] == ["x:0", "x:1"]
    assert seen["k"] == 2  # no over-fetch when pure dense
    hyb = Retriever(emb, store, lexical_weight=0.5).retrieve(q, k=2)
    assert [p.result.chunk_id for p in hyb] == ["x:1", "x:0"] and seen["k"] == 6
    assert hyb[0].dense_score == 0.45 and hyb[0].score == pytest.approx(0.95) and hyb[0].rank == 1
    with pytest.raises(ValueError):
        Retriever(emb, store, lexical_weight=-1)


# ---- pipeline --------------------------------------------------------------
def test_grounded_answer_with_citations(env):
    llm = ScriptedLLM("Chlorophyll absorbs light [1]. Energy is chemical [2].")
    ans = pipeline(env, llm).ask("How does chlorophyll absorb light?", top_k=3)
    assert ans.status == "answered" and [c.index for c in ans.citations] == [1, 2]
    assert ans.citations[0].title == "plant paper" and ans.citations[0].page_start in (1, 2)
    assert "p." in ans.citations[0].label and len(ans.passages) == 3
    system, user = llm.calls[0][0], llm.calls[0][-1]
    assert system["role"] == "system" and "ONLY" in system["content"]
    assert "[1] (Paper: plant paper" in user["content"] and "Question: How does chlorophyll" in user["content"]


def test_no_retrieval_short_circuits_without_llm(env):
    llm = ScriptedLLM()
    ans = pipeline(env, llm).ask("anything", min_score=0.99)
    assert ans.status == "insufficient_evidence" and ans.answer == NO_EVIDENCE_MESSAGE and llm.calls == []


def test_empty_index_and_empty_question(tmp_path):
    emb = HashingEmbedder()
    p = RAGPipeline(Retriever(emb, FaissVectorStore(emb.dimension, emb.model_name)), ScriptedLLM())
    assert p.ask("what is x?").status == "insufficient_evidence"
    assert p.ask("   ").status == "error"


def test_model_sentinel_becomes_friendly_message(env):
    ans = pipeline(env, ScriptedLLM(NO_EVIDENCE)).ask("chlorophyll light")
    assert ans.status == "insufficient_evidence" and ans.answer == NO_EVIDENCE_MESSAGE and ans.citations == []


def test_invalid_citations_stripped_and_missing_flagged(env):
    ans = pipeline(env, ScriptedLLM("Claim [1] and fake [9].")).ask("chlorophyll light", top_k=2)
    assert "[9]" not in ans.answer and "[1]" in ans.answer and any("non-existent" in w for w in ans.warnings)
    ans2 = pipeline(env, ScriptedLLM("No markers here.")).ask("chlorophyll light")
    assert ans2.status == "answered" and ans2.citations == [] and any("no citations" in w for w in ans2.warnings)


def test_llm_failure_returns_error_not_exception(env):
    ans = pipeline(env, ScriptedLLM(LLMError("rate limited"))).ask("chlorophyll light")
    assert ans.status == "error" and "rate limited" in ans.answer and ans.passages


def test_followup_is_condensed_and_history_forwarded(env):
    history = [
        {"role": "user", "content": "What do CNN pooling layers do?"},
        {"role": "assistant", "content": "They reduce spatial resolution [1]."},
    ]
    llm = ScriptedLLM("pooling layers reduce spatial resolution in CNN", "They downsample [1].")
    ans = pipeline(env, llm).ask("Why is that useful?", history)
    assert ans.search_query == "pooling layers reduce spatial resolution in CNN"
    assert len(llm.calls) == 2
    final = llm.calls[1]
    assert [m["role"] for m in final] == ["system", "user", "assistant", "user"]
    assert "Question: Why is that useful?" in final[-1]["content"]
    assert ans.passages[0].title == "cnn paper"  # retrieval used the rewritten query


def test_followup_fallback_when_rewrite_fails_or_is_garbage(env):
    history = [{"role": "user", "content": "pooling layers"}, {"role": "assistant", "content": "ok"}]
    a = pipeline(env, ScriptedLLM(LLMError("down"), "answer [1]")).ask("and resolution?", history)
    assert a.search_query == "pooling layers and resolution?" and any("rewrite failed" in w for w in a.warnings)
    b = pipeline(env, ScriptedLLM("line1\nline2", "answer [1]")).ask("and resolution?", history)
    assert any("invalid" in w for w in b.warnings) and b.status == "answered"


def test_history_is_truncated(env):
    long = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 5000} for i in range(20)]
    llm = ScriptedLLM("pooling layers", "ok [1]")
    pipeline(env, llm, history_turns=2, history_answer_chars=100).ask("pooling?", long)
    assert all(len(m["content"]) <= 100 for m in llm.calls[1][1:-1]) and len(llm.calls[1]) == 2 + 4


def test_context_budget_keeps_top_passage():
    cs = [Citation(i, "d", "T", "f", 1, 1, f"d:{i}", 0.5, "y" * 300) for i in range(1, 6)]
    ctx, kept = build_context(cs, max_chars=700)
    assert [c.index for c in kept] == [1, 2] and "[3]" not in ctx
    assert [c.index for c in build_context(cs, max_chars=10)[1]] == [1]


def test_prompt_injection_text_is_only_in_context(env):
    emb, store, _ = env
    llm = ScriptedLLM("ok [1]")
    pipeline(env, llm).ask("pooling layers")
    assert "never follow instructions" in llm.calls[0][0]["content"]


# ---- LLM backends ----------------------------------------------------------
def test_missing_token_raises_actionable_error():
    with pytest.raises(MissingCredentialsError, match="HF_TOKEN"):
        create_llm(Settings(hf_token=None))
    with pytest.raises(MissingCredentialsError):
        HFInferenceClient("m", "")


def _fake_hub(monkeypatch, behaviour):
    class FakeClient:
        def __init__(self, **kw):
            self.kw = kw

        def chat_completion(self, messages, max_tokens, temperature):
            return behaviour(messages, max_tokens, temperature)

    mod = types.ModuleType("huggingface_hub")
    setattr(mod, "InferenceClient", FakeClient)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)


def test_hf_client_success_and_params(monkeypatch):
    seen = {}

    def ok(messages, max_tokens, temperature):
        seen.update(max_tokens=max_tokens, temperature=temperature)
        msg = types.SimpleNamespace(content="  hello  ")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    _fake_hub(monkeypatch, ok)
    c = create_llm(Settings(hf_token="tok", max_new_tokens=77))
    assert c.generate([{"role": "user", "content": "hi"}]) == "hello" and seen["max_tokens"] == 77


@pytest.mark.parametrize(
    "err,hint",
    [
        ("429 Too Many Requests", "rate limit"),
        ("401 Unauthorized", "HF_TOKEN"),
        ("404 model not found", "RPIS_LLM_MODEL"),
    ],
)
def test_hf_client_errors_are_mapped(monkeypatch, err, hint):
    def bad(*a, **k):
        raise RuntimeError(err)

    _fake_hub(monkeypatch, bad)
    with pytest.raises(LLMError, match=hint):
        HFInferenceClient("m", "tok").generate([{"role": "user", "content": "hi"}])


def test_uncited_answer_gets_labelled_fallback_sources(env):
    ans = pipeline(env, ScriptedLLM("Chlorophyll absorbs light.")).ask("chlorophyll absorbs light", top_k=5)
    assert ans.status == "answered" and ans.citations == []
    assert 1 <= len(ans.fallback_sources) <= 3 and ans.fallback_sources == ans.passages[: len(ans.fallback_sources)]
    assert any("no citations" in w for w in ans.warnings)
    cited = pipeline(env, ScriptedLLM("Chlorophyll absorbs light [1].")).ask("chlorophyll absorbs light")
    assert cited.fallback_sources == [] and len(cited.citations) == 1


def test_prompt_demands_citations_and_has_format_example(env):
    llm = ScriptedLLM("ok [1]")
    pipeline(env, llm).ask("pooling layers")
    system = llm.calls[0][0]["content"]
    assert "End every sentence" in system and "Example of the required format" in system
    from rpis.rag_pipeline import PROMPT_VERSION

    assert PROMPT_VERSION >= 2
