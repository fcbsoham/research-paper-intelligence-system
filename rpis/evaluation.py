"""Evaluation: retrieval metrics, graded relevance, abstention, answer faithfulness, end-to-end runs.

Relevance judgments are manual: each answerable question lists ``evidence`` phrases, and a retrieved
chunk is relevant when it contains one (case/whitespace-insensitive). All numbers produced here are
MEASURED on the dataset given; reports record the embedder, config and dataset hash that produced them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pymupdf

from rpis.chunking import PaperChunker
from rpis.config import ROOT_DIR
from rpis.embeddings import Embedder
from rpis.llm import LLMClient
from rpis.logging_setup import configure_logging, get_logger
from rpis.pdf_processor import PDFProcessor
from rpis.rag_pipeline import PROMPT_VERSION, RAGPipeline
from rpis.retriever import Retriever
from rpis.vector_store import FaissVectorStore

logger = get_logger("eval")
DEFAULT_DATASET = ROOT_DIR / "eval" / "dataset.json"
RESULTS_DIR = ROOT_DIR / "eval" / "results"
DEFAULT_KS = (1, 3, 5, 10)
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


class EvaluationError(RuntimeError):
    """Invalid dataset or failed evaluation step."""


# ---------------------------------------------------------------- dataset
def normalize(text: str) -> str:
    """Lowercase and collapse whitespace; used for evidence matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


@dataclass
class EvalPaper:
    paper_id: str
    title: str
    authors: list[str]
    pages: list[str]


@dataclass
class EvalQuestion:
    id: str
    question: str
    paper_id: str | None
    evidence: list[str]
    answerable: bool = True


@dataclass
class EvalDataset:
    papers: list[EvalPaper]
    questions: list[EvalQuestion]
    description: str
    sha256: str


def load_dataset(path: Path = DEFAULT_DATASET) -> EvalDataset:
    """Load and validate a dataset JSON file."""
    raw = Path(path).read_bytes()
    try:
        d = json.loads(raw)
        papers = [EvalPaper(**p) for p in d["papers"]]
        questions = [EvalQuestion(**q) for q in d["questions"]]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Invalid dataset {path}: {exc}") from exc
    ids = {p.paper_id for p in papers}
    if len(ids) != len(papers) or len({q.id for q in questions}) != len(questions):
        raise EvaluationError("Duplicate paper or question ids.")
    for q in questions:
        if q.answerable and (not q.evidence or q.paper_id not in ids):
            raise EvaluationError(f"Answerable question {q.id} needs evidence and a valid paper_id.")
    return EvalDataset(papers, questions, d.get("description", ""), hashlib.sha256(raw).hexdigest()[:12])


def render_pdf(paper: EvalPaper) -> bytes:
    """Render a dataset paper to a real PDF so evaluation covers the full extraction pipeline."""
    doc = pymupdf.open()
    for text in paper.pages:
        page = doc.new_page()
        if page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontsize=11) < 0:
            raise EvaluationError(f"Text of '{paper.paper_id}' overflows a page; shorten it.")
    doc.set_metadata({"title": paper.title, "author": ", ".join(paper.authors)})
    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------- metrics
def precision_at_k(flags: Sequence[bool], k: int) -> float:
    """Relevant chunks in the top-k divided by k (ceiling = #relevant / k when few chunks are relevant)."""
    return sum(flags[:k]) / k


def recall_at_k(ranked_texts: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """Fraction of evidence phrases found in at least one of the top-k chunks."""
    if not evidence:
        return 0.0
    top = ranked_texts[:k]
    return sum(any(e in t for t in top) for e in evidence) / len(evidence)


def reciprocal_rank(flags: Sequence[bool]) -> float:
    return next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0)


def ndcg_at_k(grades: Sequence[int], all_grades: Sequence[int], k: int) -> float:
    """nDCG@k with graded relevance; the ideal ranking is built from every chunk's grade."""
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))
    ideal = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(all_grades, reverse=True)[:k]))
    return dcg / ideal if ideal > 0 else 0.0


# ---------------------------------------------------------------- index
@dataclass
class EvalIndex:
    store: FaissVectorStore
    retriever: Retriever
    chunk_texts: dict[str, str]  # chunk_id -> normalized text
    chunk_paper: dict[str, str]  # chunk_id -> paper_id
    embedder_name: str
    chunk_size: int
    chunk_overlap: int


def build_eval_index(
    dataset: EvalDataset,
    embedder: Embedder,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
    lexical_weight: float = 0.0,
) -> EvalIndex:
    """Render, parse, chunk and index the dataset corpus in memory (nothing is saved to disk)."""
    processor, chunker = PDFProcessor(), PaperChunker(chunk_size, chunk_overlap, min_chunk_chars=30)
    store = FaissVectorStore(embedder.dimension, embedder.model_name)
    texts, paper_of = {}, {}
    for paper in dataset.papers:
        parsed = processor.process_bytes(render_pdf(paper), f"{paper.paper_id}.pdf")
        chunks = chunker.chunk(parsed)
        if not chunks:
            raise EvaluationError(f"No chunks produced for '{paper.paper_id}'.")
        store.add_document(parsed.metadata.doc_id, chunks, embedder.embed_documents([c.page_content for c in chunks]))
        for c in chunks:
            texts[c.metadata["chunk_id"]] = normalize(c.page_content)
            paper_of[c.metadata["chunk_id"]] = paper.paper_id
    return EvalIndex(
        store,
        Retriever(embedder, store, lexical_weight),
        texts,
        paper_of,
        embedder.model_name,
        chunk_size,
        chunk_overlap,
    )


# ---------------------------------------------------------------- retrieval evaluation
@dataclass
class RetrievalReport:
    meta: dict
    metrics: dict[str, dict[str, float]]  # str(k) -> metric -> value (answerable questions only)
    abstention: dict[str, float]
    per_question: list[dict]
    threshold_table: list[dict] = field(default_factory=list)  # min_score -> pass / rejection rates


def run_retrieval_eval(
    dataset: EvalDataset, index: EvalIndex, ks: Sequence[int] = DEFAULT_KS, min_score: float = 0.20
) -> RetrievalReport:
    """Measure Precision@K, Recall@K, MRR, nDCG@K (graded) and paper-hit@K, plus abstention behaviour."""
    kmax = max(ks)
    ans = [q for q in dataset.questions if q.answerable]
    unans = [q for q in dataset.questions if not q.answerable]
    acc = {k: {"precision": [], "recall": [], "mrr": [], "ndcg": [], "paper_hit": []} for k in ks}
    per_q, top1_ans, top1_unans = [], [], []
    for q in ans:
        ev = [normalize(e) for e in q.evidence]
        hits = index.retriever.retrieve(q.question, k=kmax)
        ranked = [index.chunk_texts[h.result.chunk_id] for h in hits]
        flags = [any(e in t for e in ev) for t in ranked]
        grades = [
            2 if f else (1 if index.chunk_paper[h.result.chunk_id] == q.paper_id else 0) for f, h in zip(flags, hits)
        ]
        all_grades = [
            2 if any(e in t for e in ev) else (1 if index.chunk_paper[c] == q.paper_id else 0)
            for c, t in index.chunk_texts.items()
        ]
        for k in ks:
            acc[k]["precision"].append(precision_at_k(flags, k))
            acc[k]["recall"].append(recall_at_k(ranked, ev, k))
            acc[k]["mrr"].append(reciprocal_rank(flags[:k]))
            acc[k]["ndcg"].append(ndcg_at_k(grades, all_grades, k))
            acc[k]["paper_hit"].append(float(any(g >= 1 for g in grades[:k])))
        top1 = hits[0].dense_score if hits else 0.0
        top1_ans.append(top1)
        per_q.append(
            {
                "id": q.id,
                "first_relevant_rank": next((i + 1 for i, f in enumerate(flags) if f), None),
                "top1_score": round(top1, 4),
                "retrieved": [h.result.chunk_id for h in hits[:5]],
            }
        )
    for q in unans:
        hits = index.retriever.retrieve(q.question, k=1)
        top1_unans.append(hits[0].dense_score if hits else 0.0)
        per_q.append(
            {
                "id": q.id,
                "answerable": False,
                "top1_score": round(top1_unans[-1], 4),
                "retrieved": [h.result.chunk_id for h in hits],
            }
        )
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else float("nan")  # noqa: E731
    return RetrievalReport(
        meta={
            "embedder": index.embedder_name,
            "chunk_size": index.chunk_size,
            "chunk_overlap": index.chunk_overlap,
            "lexical_weight": index.retriever.lexical_weight,
            "min_score": min_score,
            "dataset_sha256": dataset.sha256,
            "n_answerable": len(ans),
            "n_unanswerable": len(unans),
            "n_chunks": len(index.chunk_texts),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        metrics={str(k): {m: mean(v) for m, v in acc[k].items()} for k in ks},
        abstention={
            "answerable_pass_rate": mean([s >= min_score for s in top1_ans]),
            "unanswerable_abstention_rate": mean([s < min_score for s in top1_unans]),
            "mean_top1_score_answerable": mean(top1_ans),
            "mean_top1_score_unanswerable": mean(top1_unans),
        },
        per_question=per_q,
        threshold_table=[
            {
                "min_score": t,
                "answerable_pass_rate": mean([x >= t for x in top1_ans]),
                "unanswerable_rejection_rate": mean([x < t for x in top1_unans]),
            }
            for t in THRESHOLDS
        ],
    )


# ---------------------------------------------------------------- faithfulness
_STOP = set(
    """that this with from have has had were was are been being which their there these those they them than then
 into onto over under also such more most some many much very can could should would will shall may
 might must does did doing about because while where when what who whom whose how why each other another
 both either neither only own same just not
 for and but the its our your his her you""".split()
)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_CITE = re.compile(r"\[\d+\]")


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]{4,}", text.lower()) if w not in _STOP}


def split_sentences(answer: str) -> list[str]:
    return [s.strip() for s in _SENT.split(_CITE.sub("", answer).strip()) if s.strip()]


@dataclass
class FaithfulnessResult:
    score: float  # supported sentences / judged sentences
    n_sentences: int
    unsupported: list[str]
    method: str


def heuristic_faithfulness(answer: str, passages: Sequence[str], threshold: float = 0.6) -> FaithfulnessResult:
    """Lexical proxy: a sentence is supported if >= ``threshold`` of its content words occur in the passages.

    Deterministic and offline, but crude: it cannot detect negation, wrong numbers with the right words, or
    paraphrased unsupported claims. Use :func:`llm_faithfulness` for a stronger (but model-dependent) judgment.
    """
    vocab = set().union(*[_content_words(p) for p in passages]) if passages else set()
    judged, bad = 0, []
    for s in split_sentences(answer):
        words = _content_words(s)
        if not words:
            continue
        judged += 1
        if len(words & vocab) / len(words) < threshold:
            bad.append(s)
    return FaithfulnessResult(1.0 if judged == 0 else (judged - len(bad)) / judged, judged, bad, "heuristic")


JUDGE_PROMPT = (
    "You are a strict fact-checking judge. Given CONTEXT passages and numbered ANSWER sentences, decide for each "
    "sentence whether it is fully supported by the CONTEXT alone. Reply with only a JSON array of booleans, one per "
    "sentence, in order (true = supported)."
)


def _parse_verdicts(raw: str, n: int) -> list[bool] | None:
    """Extract exactly ``n`` booleans from a judge reply (JSON array first, then true/false words)."""
    m = re.search(r"\[[^\[\]]*\]", raw, re.S)
    try:
        verdicts = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        verdicts = None
    if isinstance(verdicts, list) and len(verdicts) == n and all(isinstance(v, bool) for v in verdicts):
        return verdicts
    # Small models often reply in prose ("1. true ... 2. false"); accept that only if the verdict count is exact.
    words = re.findall(r"\b(true|false|supported|unsupported)\b", raw.lower())
    return [w in ("true", "supported") for w in words] if len(words) == n else None


def llm_faithfulness(llm: LLMClient, answer: str, passages: Sequence[str]) -> FaithfulnessResult:
    """LLM-as-judge faithfulness. Tells the judge how many sentences to score and retries once if the
    reply is malformed. Raises EvaluationError if it still cannot be parsed."""
    sentences = split_sentences(answer)
    if not sentences:
        return FaithfulnessResult(1.0, 0, [], "llm")
    n = len(sentences)
    ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{ctx}\n\nANSWER SENTENCES ({n} sentences, reply with exactly {n} booleans):\n{numbered}"
            ),
        },
    ]
    raw = llm.generate(messages)
    verdicts = _parse_verdicts(raw, n)
    if verdicts is None:
        retry = messages + [
            {"role": "assistant", "content": raw[:500]},
            {
                "role": "user",
                "content": (
                    f"That was not valid. Reply with ONLY a JSON array of exactly {n} booleans, one per sentence."
                ),
            },
        ]
        raw = llm.generate(retry)
        verdicts = _parse_verdicts(raw, n)
    if verdicts is None:
        raise EvaluationError(f"Unparseable judge output: {raw[:120]!r}")
    bad = [s for s, v in zip(sentences, verdicts) if not v]
    return FaithfulnessResult((n - len(bad)) / n, n, bad, "llm")


# ---------------------------------------------------------------- end-to-end answers
@dataclass
class AnswerReport:
    meta: dict
    summary: dict[str, float]
    per_question: list[dict] = field(default_factory=list)


def run_answer_eval(
    dataset: EvalDataset,
    index: EvalIndex,
    llm: LLMClient,
    k: int = 5,
    min_score: float = 0.20,
    use_llm_judge: bool = False,
    judge_llm: LLMClient | None = None,
) -> AnswerReport:
    """Run the full RAG pipeline on every question and measure grounding behaviour."""
    pipeline = RAGPipeline(index.retriever, llm)
    rows, judge_failures = [], 0
    for q in dataset.questions:
        a = pipeline.ask(q.question, top_k=k, min_score=min_score)
        ev = [normalize(e) for e in q.evidence]
        row = {
            "id": q.id,
            "answerable": q.answerable,
            "status": a.status,
            "answer": a.answer,
            "n_citations": len(a.citations),
        }
        if q.answerable:
            row["context_has_evidence"] = any(e in normalize(c.text) for c in a.passages for e in ev)
            row["citation_hit"] = (
                any(e in normalize(c.text) for c in a.citations for e in ev) if a.status == "answered" else None
            )
        if a.status == "answered":
            texts = [c.text for c in a.passages]
            row["faithfulness_heuristic"] = heuristic_faithfulness(a.answer, texts).score
            if use_llm_judge:
                try:
                    row["faithfulness_llm"] = llm_faithfulness(judge_llm or llm, a.answer, texts).score
                except Exception as exc:  # judge errors must not abort the run
                    judge_failures += 1
                    row["judge_error"] = str(exc)[:200]
                    logger.warning("judge failed", extra={"qid": q.id, "error": str(exc)[:100]})
        rows.append(row)
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]

    def mean(key, rs):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    summary = {
        "answer_rate_answerable": mean_bool([r["status"] == "answered" for r in ans]),
        "abstention_rate_unanswerable": mean_bool([r["status"] == "insufficient_evidence" for r in unans]),
        "error_rate": mean_bool([r["status"] == "error" for r in rows]),
        "context_recall": mean("context_has_evidence", ans),
        "citation_hit_rate": mean("citation_hit", ans),
        "answers_without_citations_rate": mean_bool([r["n_citations"] == 0 for r in ans if r["status"] == "answered"]),
        "faithfulness_heuristic": mean("faithfulness_heuristic", rows),
        "faithfulness_llm": mean("faithfulness_llm", rows),
        # Heuristic score restricted to the answers the judge also scored: a like-for-like comparison, because
        # answers whose judge output could not be parsed are often the long/problematic ones.
        "faithfulness_heuristic_on_judged": mean(
            "faithfulness_heuristic", [r for r in rows if r.get("faithfulness_llm") is not None]
        ),
        "n_judged": float(sum(r.get("faithfulness_llm") is not None for r in rows)),
        "judge_failures": float(judge_failures),
    }
    meta = {
        "embedder": index.embedder_name,
        "llm": llm.model_name,
        "judge": (judge_llm or llm).model_name if use_llm_judge else None,
        "prompt_version": PROMPT_VERSION,
        "k": k,
        "min_score": min_score,
        "chunk_size": index.chunk_size,
        "dataset_sha256": dataset.sha256,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return AnswerReport(meta, summary, rows)


def mean_bool(xs: list[bool]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


# ---------------------------------------------------------------- persistence, plots, CLI
def save_report(report, name: str, directory: Path = RESULTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(asdict(report), indent=1), encoding="utf-8")
    return path


def load_report(name: str, directory: Path = RESULTS_DIR) -> dict | None:
    path = directory / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def plot_retrieval_metrics(report: RetrievalReport | dict, path: Path) -> Path:
    """Save a Matplotlib line chart of the retrieval metrics against K."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = asdict(report) if isinstance(report, RetrievalReport) else report
    ks = sorted(int(k) for k in data["metrics"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for metric, label in [("precision", "Precision@K"), ("recall", "Recall@K"), ("mrr", "MRR@K"), ("ndcg", "nDCG@K")]:
        ax.plot(ks, [data["metrics"][str(k)][metric] for k in ks], marker="o", label=label)
    ax.set(
        xlabel="K",
        ylabel="score",
        ylim=(0, 1.05),
        xticks=ks,
        title=f"Retrieval metrics ({data['meta']['embedder'].split('/')[-1]})",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def format_retrieval_table(report: RetrievalReport | dict) -> str:
    data = asdict(report) if isinstance(report, RetrievalReport) else report
    lines = ["K    P@K    R@K    MRR    nDCG   paper-hit"]
    for k in sorted(int(x) for x in data["metrics"]):
        m = data["metrics"][str(k)]
        lines.append(
            f"{k:<4} {m['precision']:.3f}  {m['recall']:.3f}  {m['mrr']:.3f}  {m['ndcg']:.3f}  {m['paper_hit']:.3f}"
        )
    return "\n".join(lines)


def format_threshold_table(report: RetrievalReport | dict) -> str:
    """Trade-off between answering real questions and rejecting unanswerable ones, per min_score."""
    data = asdict(report) if isinstance(report, RetrievalReport) else report
    lines = ["min_score  answerable_pass  unanswerable_rejected"]
    for r in data.get("threshold_table", []):
        lines.append(
            f"{r['min_score']:<10.2f} {r['answerable_pass_rate']:<16.2f} {r['unanswerable_rejection_rate']:.2f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: ``python -m rpis.evaluation {retrieval,sweep,answers}`` (uses the REAL configured models)."""
    from rpis.config import Settings
    from rpis.embeddings import SentenceTransformerEmbedder
    from rpis.llm import create_llm

    p = argparse.ArgumentParser(prog="python -m rpis.evaluation")
    p.add_argument("mode", choices=["retrieval", "sweep", "answers"])
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--chunk-size", type=int, default=350)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--lexical-weight", type=float, default=0.0)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--llm-judge", action="store_true", help="also score faithfulness with an LLM judge")
    p.add_argument(
        "--judge-model", default=None, metavar="MODEL_ID", help="judge model id; use a stronger one than the generator"
    )
    p.add_argument(
        "--judge-provider",
        choices=["hf_inference", "hf_local"],
        default=None,
        help="where the judge runs (default: same as the generator). Use hf_inference (needs HF_TOKEN) to judge with a "
        "large hosted model while generating locally.",
    )
    args = p.parse_args(argv)
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    min_score = settings.min_score if args.min_score is None else args.min_score
    dataset = load_dataset(args.dataset)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_batch_size)
    if args.mode == "sweep":
        for size, overlap in [(250, 40), (350, 50), (600, 100), (1000, 150)]:
            for w in (0.0, 0.2):
                rep = run_retrieval_eval(
                    dataset, build_eval_index(dataset, embedder, size, overlap, w), min_score=min_score
                )
                m = rep.metrics["5"]
                print(
                    f"chunk={size:<5} lex={w:<4} P@5={m['precision']:.3f} R@5={m['recall']:.3f} "
                    f"MRR@5={m['mrr']:.3f} nDCG@5={m['ndcg']:.3f}"
                )
        return
    index = build_eval_index(dataset, embedder, args.chunk_size, args.chunk_overlap, args.lexical_weight)
    if args.mode == "retrieval":
        rep = run_retrieval_eval(dataset, index, min_score=min_score)
        print(format_retrieval_table(rep))
        print(json.dumps(rep.abstention, indent=1))
        print(format_threshold_table(rep))
        print(
            "saved:",
            save_report(rep, "retrieval_latest"),
            plot_retrieval_metrics(rep, RESULTS_DIR / "retrieval_latest.png"),
        )
    else:
        judge = None
        if args.judge_model or args.judge_provider:
            judge = create_llm(
                replace(
                    settings,
                    llm_model=args.judge_model or settings.llm_model,
                    llm_provider=args.judge_provider or settings.llm_provider,
                )
            )
        rep = run_answer_eval(dataset, index, create_llm(settings), args.k, min_score, args.llm_judge, judge)
        print(json.dumps(rep.summary, indent=1))
        print("saved:", save_report(rep, "answers_latest"))


if __name__ == "__main__":
    main()
