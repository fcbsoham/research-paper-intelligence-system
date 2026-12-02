from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rpis.config import Settings
from rpis.embeddings import ModelLoadError
from rpis.services import build_services, process_uploads, reset_index
from rpis.vector_store import FaissVectorStore, ModelMismatchError
from tests import ui_harness
from tests.conftest import make_pdf
from tests.fakes import HashingEmbedder, ScriptedLLM

CNN = "Convolutional neural networks learn image filters. Pooling layers reduce spatial resolution. "
PLANT = "Photosynthesis converts sunlight into chemical energy inside chloroplasts. Chlorophyll absorbs light. "


@pytest.fixture(autouse=True)
def isolated_results_dir(tmp_path, monkeypatch):
    """UI tests must not depend on evaluation results saved in the real eval/results folder."""
    monkeypatch.setattr("rpis.ui.RESULTS_DIR", tmp_path / "eval_results")


def settings_for(tmp_path) -> Settings:
    return Settings(
        min_score=0.20,
        chunk_size=400,
        chunk_overlap=60,
        papers_dir=tmp_path / "p",
        index_dir=tmp_path / "i",
        log_dir=tmp_path / "l",
        hf_token=None,
    )


def pdf(topic, title):
    return make_pdf([topic * 6, topic * 6], title=title)


@pytest.fixture
def services(tmp_path):
    return build_services(
        settings_for(tmp_path), embedder=HashingEmbedder(), llm=ScriptedLLM("Chlorophyll absorbs light [1].")
    )


@pytest.fixture
def filled(services):
    outcomes = process_uploads(services, [("cnn.pdf", pdf(CNN, "CNN paper")), ("plant.pdf", pdf(PLANT, "Plant paper"))])
    assert [o.status for o in outcomes] == ["added", "added"]
    return services


def run_app(services) -> AppTest:
    ui_harness.SERVICES = services
    at = AppTest.from_function(ui_harness.script, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


# ---- services --------------------------------------------------------------
def test_process_uploads_mixed_batch(services):
    good = pdf(CNN, "CNN paper")
    out = process_uploads(
        services, [("a.pdf", good), ("bad.pdf", b"nope"), ("dup.pdf", good), ("blank.pdf", make_pdf([None, None]))]
    )
    assert [o.status for o in out] == ["added", "error", "duplicate", "no_text"]
    assert "not a valid PDF" in out[1].message and len(services.registry.list()) == 1


def test_missing_token_is_not_fatal(tmp_path):
    s = build_services(settings_for(tmp_path), embedder=HashingEmbedder())
    assert s.llm is None and s.llm_error is not None and "HF_TOKEN" in s.llm_error and s.pipeline() is None


def test_index_persists_and_model_mismatch_detected(tmp_path):
    cfg = settings_for(tmp_path)
    s1 = build_services(cfg, embedder=HashingEmbedder(), llm=ScriptedLLM())
    process_uploads(s1, [("a.pdf", pdf(CNN, "CNN paper"))])
    s2 = build_services(cfg, embedder=HashingEmbedder(), llm=ScriptedLLM())
    assert len(s2.store) == len(s1.store) > 0 and len(s2.registry.list()) == 1

    class Other(HashingEmbedder):
        model_name = "other/model"

    with pytest.raises(ModelMismatchError):
        build_services(cfg, embedder=Other(), llm=ScriptedLLM())
    reset_index(cfg)
    assert len(build_services(cfg, embedder=Other(), llm=ScriptedLLM()).store) == 0


# ---- UI --------------------------------------------------------------------
def test_empty_library_disables_chat(services):
    at = run_app(services)
    assert any("library is empty" in i.value for i in at.info)
    assert at.chat_input[0].disabled


def test_missing_llm_shows_error_and_disables_chat(tmp_path):
    s = build_services(settings_for(tmp_path), embedder=HashingEmbedder())
    process_uploads(s, [("a.pdf", pdf(CNN, "CNN paper"))])
    at = run_app(s)
    assert any("Chat is disabled" in e.value and "HF_TOKEN" in e.value for e in at.error)
    assert at.chat_input[0].disabled


def test_chat_flow_shows_answer_sources_and_passages(filled):
    at = run_app(filled)
    assert not at.chat_input[0].disabled
    at.chat_input[0].set_value("How does chlorophyll absorb light?").run()
    assert not at.exception, at.exception
    roles = [m.name for m in at.chat_message]
    assert roles == ["user", "assistant"]
    assistant = at.chat_message[1]
    assert "Chlorophyll absorbs light [1]." in assistant.markdown[0].value
    assert any("Plant paper, p." in md.value for md in assistant.markdown)
    assert any("Retrieved passages" in e.label for e in assistant.expander)
    assert len(at.session_state.messages) == 2


def test_followup_keeps_history(tmp_path):
    llm = ScriptedLLM("first answer [1]", "pooling layers resolution", "second answer [1]")
    s = build_services(settings_for(tmp_path), embedder=HashingEmbedder(), llm=llm)
    process_uploads(s, [("cnn.pdf", pdf(CNN, "CNN paper"))])
    at = run_app(s)
    at.chat_input[0].set_value("What do pooling layers do?").run()
    at.chat_input[0].set_value("Why does that matter?").run()
    assert not at.exception, at.exception
    assert len(at.session_state.messages) == 4
    assert at.session_state.messages[3]["answer"].search_query == "pooling layers resolution"


def test_high_threshold_gives_insufficient_evidence(filled):
    at = run_app(filled)
    at.sidebar.slider[1].set_value(0.9).run()  # minimum similarity
    at.chat_input[0].set_value("chlorophyll light").run()
    msgs = at.session_state.messages
    assert msgs[-1]["answer"].status == "insufficient_evidence"
    assert "could not find enough evidence" in at.chat_message[1].markdown[0].value


def test_document_selection_scopes_retrieval(filled):
    ids = {d.title: d.doc_id for d in filled.registry.list()}
    at = run_app(filled)
    at.sidebar.multiselect[0].set_value([ids["CNN paper"]]).run()
    at.chat_input[0].set_value("pooling layers resolution").run()
    answer = at.session_state.messages[-1]["answer"]
    assert answer.passages and {c.doc_id for c in answer.passages} == {ids["CNN paper"]}
    next(b for b in at.sidebar.button if b.label == "Clear conversation").click().run()  # avoid follow-up rewriting
    at.sidebar.multiselect[0].set_value([ids["Plant paper"]]).run()  # CNN-only wording, plant-only scope
    at.chat_input[0].set_value("pooling layers resolution").run()
    assert at.session_state.messages[-1]["answer"].status == "insufficient_evidence"


def test_clear_conversation(filled):
    at = run_app(filled)
    at.chat_input[0].set_value("chlorophyll").run()
    assert at.session_state.messages
    next(b for b in at.sidebar.button if b.label == "Clear conversation").click().run()
    assert at.session_state.messages == []


def test_library_lists_and_deletes(filled):
    at = run_app(filled)
    assert len(at.tabs) == 3 and len(at.dataframe) == 1
    next(b for b in at.button if b.label == "Delete").click().run()
    assert not at.exception, at.exception
    assert len(filled.registry.list()) == 1 and len(filled.store.list_documents()) == 1
    assert len(FaissVectorStore.load(filled.settings.index_dir)) == len(filled.store)  # persisted


def test_entry_point_reports_model_load_failure(monkeypatch):
    class Broken:
        def __init__(self, *a, **k):
            self.model_name = "broken"

        @property
        def dimension(self):
            raise ModelLoadError("Could not load embedding model 'broken': offline")

    monkeypatch.setattr("rpis.services.SentenceTransformerEmbedder", Broken)
    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert any("Could not load embedding model" in e.value for e in at.error)


def test_evaluation_tab_runs_and_displays_measured_results(filled, tmp_path, monkeypatch):
    monkeypatch.setattr("rpis.ui.RESULTS_DIR", tmp_path / "res")
    at = run_app(filled)
    assert any("No saved evaluation" in i.value for i in at.info)
    next(b for b in at.button if b.label.startswith("Run retrieval evaluation")).click().run()
    assert not at.exception, at.exception
    assert (tmp_path / "res" / "retrieval_latest.json").exists()
    assert any("test/hashing-embedder" in c.value for c in at.caption)
    assert any("Abstention" in m.value for m in at.markdown)
