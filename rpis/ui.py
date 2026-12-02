"""Streamlit interface. ``render(services, ...)`` is separated from wiring so it can be tested."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from rpis.evaluation import (
    RESULTS_DIR,
    EvaluationError,
    build_eval_index,
    load_dataset,
    load_report,
    run_retrieval_eval,
    save_report,
)
from rpis.rag_pipeline import RAGAnswer
from rpis.services import Services, process_uploads

STATUS_ICON = {"added": "✅", "duplicate": "♻️", "no_text": "⚠️", "error": "❌"}


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("processed_uploads", set())
    st.session_state.setdefault("upload_log", [])


def _sidebar(services: Services) -> dict:
    s = services.settings
    with st.sidebar:
        st.header("Add papers")
        files = st.file_uploader("Upload research papers (PDF)", type="pdf", accept_multiple_files=True)
        if st.button("Index uploaded papers", disabled=not files, width="stretch"):
            todo = [f for f in files if f.file_id not in st.session_state.processed_uploads]
            if todo:
                with st.spinner("Extracting, embedding and indexing (first run downloads the embedding model)..."):
                    outcomes = process_uploads(services, [(f.name, f.getvalue()) for f in todo])
                st.session_state.processed_uploads.update(f.file_id for f in todo)
                st.session_state.upload_log = outcomes
            else:
                st.info("These files were already processed.")
        for o in st.session_state.upload_log:
            (st.error if o.status == "error" else st.warning if o.status in ("no_text", "duplicate") else st.success)(
                f"{STATUS_ICON[o.status]} {o.message}"
            )
            for w in o.result.warnings if o.result else []:
                st.caption(f"↳ {w}")

        st.header("Search scope")
        docs = {m.doc_id: m for m in services.registry.list()}
        selected = st.multiselect(
            "Papers to search (empty = all)",
            list(docs),
            format_func=lambda d: docs[d].title[:60],
            key="selected_docs",
        )
        st.header("Retrieval settings")
        top_k = st.slider("Passages to retrieve (top-K)", 1, 15, s.top_k)
        min_score = st.slider(
            "Minimum similarity",
            0.0,
            0.9,
            float(s.min_score),
            0.05,
            help="Passages below this cosine similarity are discarded. "
            "If nothing passes, the app says evidence is insufficient.",
        )
        lexical = st.slider(
            "Keyword re-ranking weight",
            0.0,
            0.5,
            0.0,
            0.05,
            help="0 = pure semantic ranking. Higher values boost passages containing the question's words.",
        )
        if st.button("Clear conversation", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        st.caption(f"Embeddings: `{services.embedder.model_name}`")
        st.caption(f"LLM: `{services.llm.model_name}`" if services.llm else "LLM: not configured")
    return {"doc_ids": selected or None, "top_k": top_k, "min_score": min_score, "lexical": lexical}


def _score_chart(answer: RAGAnswer):
    df = pd.DataFrame(
        {
            "Passage": [f"[{c.index}]" for c in answer.passages],
            "Similarity": [c.score for c in answer.passages],
            "Cited": ["yes" if c in answer.citations else "no" for c in answer.passages],
        }
    )
    fig = px.bar(
        df,
        x="Passage",
        y="Similarity",
        color="Cited",
        height=220,
        color_discrete_map={"yes": "#2e7d32", "no": "#9e9e9e"},
    )
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    return fig


def _show_answer(answer: RAGAnswer, idx: int) -> None:
    for w in answer.warnings:
        st.warning(w)
    if answer.citations:
        st.markdown("**Sources**")
        for c in answer.citations:
            st.markdown(
                f"- **[{c.index}]** {c.label}  \n  <small>`{c.filename}` · similarity {c.score:.2f}</small>",
                unsafe_allow_html=True,
            )
    if answer.fallback_sources and not answer.citations:
        st.markdown("**Closest retrieved passages** (the model did not cite any source, so these are not confirmed)")
        for c in answer.fallback_sources:
            st.markdown(f"- **[{c.index}]** {c.label} · similarity {c.score:.2f}")
    if answer.passages:
        with st.expander(f"Retrieved passages ({len(answer.passages)})"):
            if answer.search_query != answer.question:
                st.caption(f"Search query used: _{answer.search_query}_")
            st.plotly_chart(_score_chart(answer), width="stretch", key=f"chart_{idx}")
            for c in answer.passages:
                cited = " · cited" if c in answer.citations else ""
                st.markdown(f"**[{c.index}] {c.label}** · similarity {c.score:.2f}{cited}")
                st.text(c.text)


def _chat_tab(services: Services, opts: dict) -> None:
    pipeline = services.pipeline()
    if pipeline is None:
        st.error(f"Chat is disabled: {services.llm_error or 'no LLM configured.'}")
    elif len(services.store) == 0:
        st.info("The library is empty. Upload and index at least one PDF in the sidebar to start asking questions.")
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant" and m.get("answer"):
                st.markdown(m["content"])
                _show_answer(m["answer"], i)
            else:
                st.markdown(m["content"])
    question = st.chat_input("Ask a question about your papers", disabled=pipeline is None or len(services.store) == 0)
    if question and pipeline:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching papers and generating an answer..."):
            services.retriever.lexical_weight = opts["lexical"]
            try:
                answer = pipeline.ask(
                    question, history, top_k=opts["top_k"], doc_ids=opts["doc_ids"], min_score=opts["min_score"]
                )
            except Exception as exc:  # never let one bad turn crash the app
                st.session_state.messages.append({"role": "assistant", "content": f"Unexpected error: {exc}"})
                st.rerun()
        st.session_state.messages.append({"role": "assistant", "content": answer.answer, "answer": answer})
        st.rerun()


def _delete_doc(services: Services, doc_id: str) -> None:
    """on_click callback (runs before widgets are re-instantiated, so widget state may be edited)."""
    services.ingestor.remove(doc_id)
    st.session_state.selected_docs = [x for x in st.session_state.get("selected_docs", []) if x != doc_id]


def _library_tab(services: Services) -> None:
    docs = services.registry.list()
    if not docs:
        st.info("No papers indexed yet.")
        return
    counts = services.store.list_documents()
    df = pd.DataFrame(
        [
            {
                "Title": d.title,
                "Authors": ", ".join(d.authors) or "—",
                "Pages": d.num_pages,
                "Empty pages": d.num_empty_pages,
                "Chunks": counts.get(d.doc_id, 0),
                "File": d.filename,
                "Date": d.creation_date or "—",
            }
            for d in docs
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)
    fig = px.bar(df, x="Title", y="Chunks", height=260)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch", key="library_chart")
    st.subheader("Remove a paper")
    for d in docs:
        c1, c2 = st.columns([5, 1])
        c1.write(f"{d.title}  \n<small>{d.filename}</small>", unsafe_allow_html=True)
        c2.button("Delete", key=f"del_{d.doc_id}", on_click=_delete_doc, args=(services, d.doc_id))


def _eval_tab(services: Services, opts: dict) -> None:
    st.markdown(
        "Measures retrieval on the bundled **synthetic** evaluation set (manually annotated questions). "
        "Results describe the embedder named in the report, on a small dataset: treat them as indicative."
    )
    if st.button("Run retrieval evaluation with the current embedder"):
        with st.spinner("Indexing the evaluation corpus and running all questions..."):
            try:
                dataset = load_dataset()
                report = run_retrieval_eval(
                    dataset, build_eval_index(dataset, services.embedder), min_score=opts["min_score"]
                )
                save_report(report, "retrieval_latest", RESULTS_DIR)
            except EvaluationError as exc:
                st.error(f"Evaluation failed: {exc}")
    data = load_report("retrieval_latest", RESULTS_DIR)
    if not data:
        st.info("No saved evaluation yet. Run it above, or use `python -m rpis.evaluation retrieval`.")
        return
    m = data["meta"]
    st.caption(
        f"Embedder `{m['embedder']}` · chunk size {m['chunk_size']} · keyword weight {m['lexical_weight']} · "
        f"{m['n_answerable']} answerable + {m['n_unanswerable']} unanswerable questions · "
        f"{m['n_chunks']} chunks · {m['created']}"
    )
    rows = [
        {
            "K": int(k),
            "Precision@K": v["precision"],
            "Recall@K": v["recall"],
            "MRR": v["mrr"],
            "nDCG@K": v["ndcg"],
            "Paper hit@K": v["paper_hit"],
        }
        for k, v in data["metrics"].items()
    ]
    df = pd.DataFrame(rows).sort_values("K")
    st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "K"}), hide_index=True, width="stretch")
    st.plotly_chart(
        px.line(
            df.melt("K", var_name="Metric", value_name="Score"),
            x="K",
            y="Score",
            color="Metric",
            markers=True,
            height=300,
        ),
        width="stretch",
        key="eval_chart",
    )
    if data.get("threshold_table"):
        tdf = pd.DataFrame(data["threshold_table"]).rename(
            columns={
                "min_score": "Min similarity",
                "answerable_pass_rate": "Answerable questions kept",
                "unanswerable_rejection_rate": "Unanswerable questions rejected",
            }
        )
        st.caption("Raising the minimum similarity rejects more unanswerable questions but may also drop real ones.")
        st.dataframe(tdf, hide_index=True, width="stretch")
    a = data["abstention"]
    st.markdown(
        f"**Abstention** (min similarity {m['min_score']}): answerable questions passing the threshold "
        f"{a['answerable_pass_rate']:.0%}; unanswerable questions correctly rejected "
        f"{a['unanswerable_abstention_rate']:.0%}. Mean top-1 similarity: answerable "
        f"{a['mean_top1_score_answerable']:.2f} vs unanswerable {a['mean_top1_score_unanswerable']:.2f}."
    )


def render(services: Services) -> None:
    """Render the whole application."""
    _init_state()
    st.title("📚 Research Paper Intelligence System")
    st.caption(
        "Ask questions about your papers. Answers cite paper and page, and the app says so when evidence is missing."
    )
    opts = _sidebar(services)
    chat, library, evaluation = st.tabs(["Chat", "Library", "Evaluation"])
    with chat:
        _chat_tab(services, opts)
    with library:
        _library_tab(services)
    with evaluation:
        _eval_tab(services, opts)
