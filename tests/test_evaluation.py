import json
import math

import pytest

from rpis.evaluation import (
    EvalPaper,
    EvaluationError,
    FaithfulnessResult,
    build_eval_index,
    format_retrieval_table,
    format_threshold_table,
    heuristic_faithfulness,
    llm_faithfulness,
    load_dataset,
    load_report,
    ndcg_at_k,
    normalize,
    plot_retrieval_metrics,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    render_pdf,
    run_answer_eval,
    run_retrieval_eval,
    save_report,
    split_sentences,
)
from rpis.pdf_processor import PDFProcessor
from tests.fakes import FirstPassageLLM, HallucinatingLLM, HashingEmbedder, OracleEmbedder, ScriptedLLM


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


# ---- dataset ---------------------------------------------------------------
def test_dataset_shape(dataset):
    assert len(dataset.papers) == 4
    assert sum(q.answerable for q in dataset.questions) == 20 and sum(not q.answerable for q in dataset.questions) == 4


def test_every_evidence_phrase_exists_exactly_once_in_extracted_text(dataset):
    """Annotation check against the REAL extraction pipeline (catches typos and ambiguous evidence)."""
    full = {}
    for p in dataset.papers:
        parsed = PDFProcessor().process_bytes(render_pdf(p), f"{p.paper_id}.pdf")
        full[p.paper_id] = normalize(" ".join(pg.text for pg in parsed.pages))
    corpus = " ".join(full.values())
    for q in dataset.questions:
        if not q.answerable:
            continue
        ev = normalize(q.evidence[0])
        assert corpus.count(ev) == 1, f"{q.id}: evidence occurs {corpus.count(ev)}x"
        assert ev in full[q.paper_id], f"{q.id}: evidence not in its declared paper"


def test_unanswerable_questions_share_no_evidence_words(dataset):
    corpus = normalize(" ".join(pg for p in dataset.papers for pg in p.pages))
    for q in dataset.questions:
        if not q.answerable:
            assert "world cup" not in corpus and "carbon footprint" not in corpus


def test_invalid_datasets_rejected(tmp_path):
    bad = {
        "papers": [{"paper_id": "a", "title": "t", "authors": [], "pages": ["x"]}],
        "questions": [{"id": "q", "question": "?", "paper_id": "zzz", "evidence": ["e"]}],
    }
    path = tmp_path / "d.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(EvaluationError):
        load_dataset(path)
    path.write_text("{oops")
    with pytest.raises(EvaluationError):
        load_dataset(path)


def test_render_pdf_overflow_detected():
    with pytest.raises(EvaluationError):
        render_pdf(EvalPaper("x", "t", [], ["word " * 5000]))


# ---- metrics (hand-computed) ----------------------------------------------
def test_basic_metrics():
    flags = [False, True, False, True]
    assert precision_at_k(flags, 2) == 0.5 and precision_at_k(flags, 4) == 0.5 and precision_at_k(flags, 1) == 0.0
    assert reciprocal_rank(flags) == 0.5 and reciprocal_rank([False, False]) == 0.0 and reciprocal_rank([True]) == 1.0
    texts = ["alpha beta", "gamma", "delta"]
    assert recall_at_k(texts, ["alpha", "delta"], 1) == 0.5 and recall_at_k(texts, ["alpha", "delta"], 3) == 1.0
    assert recall_at_k(texts, [], 3) == 0.0


def test_ndcg_hand_computed_and_bounds():
    got = ndcg_at_k([0, 2, 0, 1], [2, 1, 1, 0, 0], 3)
    expected = (3 / math.log2(3)) / (3 / 1 + 1 / math.log2(3) + 1 / 2)  # ideal top-3 grades: [2, 1, 1]
    assert got == pytest.approx(expected)
    assert ndcg_at_k([2, 1], [2, 1, 0], 2) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0], [0, 0], 2) == 0.0


# ---- retrieval run -----------------------------------------------------------
def test_oracle_embedder_gives_perfect_scores_and_full_abstention(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))
    rep = run_retrieval_eval(dataset, index)
    for k in ("1", "3", "5", "10"):
        assert rep.metrics[k]["mrr"] == 1.0 and rep.metrics[k]["recall"] == 1.0 and rep.metrics[k]["paper_hit"] == 1.0
    assert rep.metrics["1"]["precision"] == 1.0
    assert rep.abstention["unanswerable_abstention_rate"] == 1.0 and rep.abstention["answerable_pass_rate"] == 1.0
    assert rep.meta["n_chunks"] == len(index.chunk_texts) > 20 and rep.meta["embedder"] == "test/oracle-embedder"


def test_baseline_embedder_metrics_are_sane_and_monotone(dataset):
    rep = run_retrieval_eval(dataset, build_eval_index(dataset, HashingEmbedder()))
    ks = sorted(int(k) for k in rep.metrics)
    recalls = [rep.metrics[str(k)]["recall"] for k in ks]
    mrrs = [rep.metrics[str(k)]["mrr"] for k in ks]
    assert recalls == sorted(recalls) and mrrs == sorted(mrrs)
    assert rep.metrics["1"]["precision"] == pytest.approx(rep.metrics["1"]["mrr"])
    assert all(0 <= v <= 1 for m in rep.metrics.values() for v in m.values())
    assert 0 < rep.metrics["1"]["recall"] < 1  # informative (not trivially 0 or 1) for a lexical baseline
    assert len(rep.per_question) == 24 and sum(not r.get("answerable", True) for r in rep.per_question) == 4


def test_lexical_weight_is_recorded_and_changes_nothing_structurally(dataset):
    rep = run_retrieval_eval(dataset, build_eval_index(dataset, HashingEmbedder(), lexical_weight=0.3))
    assert rep.meta["lexical_weight"] == 0.3 and set(rep.metrics) == {"1", "3", "5", "10"}


def test_report_persistence_plot_and_table(dataset, tmp_path):
    rep = run_retrieval_eval(dataset, build_eval_index(dataset, HashingEmbedder()))
    path = save_report(rep, "r", tmp_path)
    loaded = load_report("r", tmp_path)
    assert loaded is not None
    assert loaded["metrics"]["5"] == pytest.approx(rep.metrics["5"]) and path.exists()
    assert load_report("missing", tmp_path) is None
    png = plot_retrieval_metrics(loaded, tmp_path / "p.png")
    assert png.exists() and png.stat().st_size > 1000
    assert "P@K" in format_retrieval_table(loaded)


# ---- faithfulness ------------------------------------------------------------
PASSAGES = [
    "Because passage vectors do not depend on the query, they can be computed once offline and stored in an index."
]


def test_split_sentences_strips_citations():
    parts = split_sentences("First claim [1]. Second claim [2][3]! Third?")
    assert len(parts) == 3 and "[" not in "".join(parts) and parts[0].startswith("First claim")


def test_heuristic_faithfulness_separates_grounded_from_fabricated():
    good = heuristic_faithfulness("Passage vectors can be computed once offline and stored in an index [1].", PASSAGES)
    bad = heuristic_faithfulness("The model was trained on four billion tokens using specialised TPUs.", PASSAGES)
    mixed = heuristic_faithfulness(
        "Passage vectors are computed once offline. The model was trained on billions of TPUs.", PASSAGES
    )
    assert good.score == 1.0 and bad.score == 0.0 and mixed.score == 0.5
    assert mixed.unsupported == ["The model was trained on billions of TPUs."] and mixed.n_sentences == 2
    assert (
        heuristic_faithfulness("", PASSAGES).score == 1.0 and heuristic_faithfulness("Anything here.", []).score == 0.0
    )


def test_llm_judge_parsing_and_failures():
    ans = "Vectors are computed offline. The sky is green."
    res = llm_faithfulness(ScriptedLLM("Verdicts: [true, false]"), ans, PASSAGES)
    assert res.score == 0.5 and res.unsupported == ["The sky is green."] and res.method == "llm"
    for bad in ["no json", "[true]", "[1, 2]", "[true, maybe]"]:
        with pytest.raises(EvaluationError):
            llm_faithfulness(ScriptedLLM(bad), ans, PASSAGES)
    assert isinstance(llm_faithfulness(ScriptedLLM(), "", PASSAGES), FaithfulnessResult)


# ---- end-to-end answers --------------------------------------------------------
def test_answer_eval_with_faithful_llm_and_oracle_retrieval(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))
    llm = FirstPassageLLM()
    rep = run_answer_eval(dataset, index, llm)
    s = rep.summary
    assert s["answer_rate_answerable"] == 1.0 and s["abstention_rate_unanswerable"] == 1.0 and s["error_rate"] == 0.0
    assert s["context_recall"] == 1.0 and s["citation_hit_rate"] == 1.0 and s["faithfulness_heuristic"] == 1.0
    assert llm.calls == 20  # the LLM is never called for unanswerable questions (no evidence retrieved)
    assert math.isnan(s["faithfulness_llm"])


def test_answer_eval_detects_hallucination(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))
    rep = run_answer_eval(dataset, index, HallucinatingLLM())
    assert rep.summary["faithfulness_heuristic"] == 0.0 and rep.summary["abstention_rate_unanswerable"] == 1.0


def test_answer_eval_with_llm_judge_tolerates_judge_failures(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))

    class Mixed(FirstPassageLLM):
        def generate(self, messages):
            if messages[0]["content"].startswith("You are a strict"):
                return "garbage"
            return super().generate(messages)

    rep = run_answer_eval(dataset, index, Mixed(), use_llm_judge=True)
    assert rep.summary["judge_failures"] == 20 and rep.summary["error_rate"] == 0.0


def test_threshold_table_is_monotone_and_oracle_rejects_unanswerable(dataset):
    rep = run_retrieval_eval(dataset, build_eval_index(dataset, OracleEmbedder(dataset)))
    table = rep.threshold_table
    assert [r["min_score"] for r in table] == sorted(r["min_score"] for r in table) and len(table) >= 5
    assert all(r["unanswerable_rejection_rate"] == 1.0 for r in table)
    pass_rates = [r["answerable_pass_rate"] for r in table]
    assert pass_rates == sorted(pass_rates, reverse=True) and pass_rates[0] == 1.0
    assert "min_score" in format_threshold_table(rep)
    base = run_retrieval_eval(dataset, build_eval_index(dataset, HashingEmbedder()))
    rej = [r["unanswerable_rejection_rate"] for r in base.threshold_table]
    assert rej == sorted(rej)  # raising the threshold can only reject more


def test_answer_eval_reports_missing_citations_and_judge_errors(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))

    class NoMarkers(FirstPassageLLM):
        def generate(self, messages):
            return super().generate(messages).replace(" [1]", "")

    rep = run_answer_eval(dataset, index, NoMarkers(), use_llm_judge=True)
    assert rep.summary["answers_without_citations_rate"] == 1.0 and rep.summary["citation_hit_rate"] == 0.0
    answered = [r for r in rep.per_question if r["status"] == "answered"]
    assert answered and all("judge_error" in r and r["n_citations"] == 0 for r in answered)
    ok = run_answer_eval(dataset, index, FirstPassageLLM())
    assert ok.summary["answers_without_citations_rate"] == 0.0


def test_embedder_handles_renamed_dimension_method(monkeypatch):
    import sys
    import types

    def fake_module(method):
        class Model:
            def __init__(self, *a, **k):
                pass

        setattr(Model, method, lambda self: 384)
        mod = types.ModuleType("sentence_transformers")
        setattr(mod, "SentenceTransformer", Model)
        return mod

    from rpis.embeddings import SentenceTransformerEmbedder

    for method in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module(method))
        assert SentenceTransformerEmbedder().dimension == 384


def test_llm_judge_accepts_prose_verdicts_when_count_is_exact():
    ans = "Vectors are computed offline. The sky is green."
    ok = llm_faithfulness(ScriptedLLM("1. true, it is stated.\n2. false, nothing about the sky."), ans, PASSAGES)
    assert ok.score == 0.5 and ok.unsupported == ["The sky is green."]
    assert llm_faithfulness(ScriptedLLM("Supported, unsupported"), ans, PASSAGES).score == 0.5
    with pytest.raises(EvaluationError):  # wrong number of verdicts must still be rejected
        llm_faithfulness(ScriptedLLM("true, true, false"), ans, PASSAGES)


def test_answer_eval_summary_reports_judge_coverage_and_separate_judge(dataset):
    index = build_eval_index(dataset, OracleEmbedder(dataset))

    class Judge:
        model_name = "test/strong-judge"

        def __init__(self):
            self.calls = 0

        def generate(self, messages):
            self.calls += 1
            return "[true]"

    judge = Judge()
    rep = run_answer_eval(dataset, index, FirstPassageLLM(), use_llm_judge=True, judge_llm=judge)
    assert judge.calls == 20 and rep.meta["judge"] == "test/strong-judge" and rep.meta["prompt_version"] >= 2
    s = rep.summary
    assert s["n_judged"] + s["judge_failures"] == 20
    assert s["faithfulness_heuristic_on_judged"] == 1.0 or math.isnan(s["faithfulness_heuristic_on_judged"])


def test_judge_is_told_the_sentence_count_and_retries_once_on_bad_output():
    ans = "Vectors are computed offline. The sky is green."
    llm = ScriptedLLM("[]\n[]", "[true, false]")
    res = llm_faithfulness(llm, ans, PASSAGES)
    assert res.score == 0.5 and len(llm.calls) == 2
    assert "exactly 2 booleans" in llm.calls[0][-1]["content"]
    assert "exactly 2 booleans" in llm.calls[1][-1]["content"] and llm.calls[1][-2]["role"] == "assistant"
    ok_first = ScriptedLLM("[true, true]")
    llm_faithfulness(ok_first, ans, PASSAGES)
    assert len(ok_first.calls) == 1  # no retry when the first reply is valid


def test_cli_judge_provider_overrides_generator_provider(monkeypatch, tmp_path):
    import rpis.evaluation as ev
    from types import SimpleNamespace

    created = []

    def fake_create(settings):
        created.append((settings.llm_provider, settings.llm_model))
        return FirstPassageLLM()

    monkeypatch.setattr("rpis.llm.create_llm", fake_create)
    monkeypatch.setattr(
        "rpis.embeddings.SentenceTransformerEmbedder", lambda *a, **k: OracleEmbedder(ev.load_dataset())
    )
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "save_report", lambda rep, name, directory=tmp_path: tmp_path / name)
    from rpis.config import Settings as S

    monkeypatch.setattr(
        S,
        "from_env",
        classmethod(
            lambda cls, env_file=None: cls(**{"llm_provider": "hf_local", "llm_model": "gen/1.5B"})
        ),
    )
    ev.main(["answers", "--llm-judge", "--judge-model", "big/72B", "--judge-provider", "hf_inference"])
    assert ("hf_local", "gen/1.5B") in created and ("hf_inference", "big/72B") in created

