# Research Paper Intelligence System (RPIS)

A Retrieval-Augmented Generation (RAG) assistant for academic papers. Upload PDFs, ask questions in natural language,
and get answers that cite **paper and page**. When the retrieved passages do not contain the answer, the system says so
instead of guessing. It runs on a laptop CPU and needs no paid API.

**Highlights:** page-aware chunking and citations · cosine search with FAISS · duplicate detection and embedding cache ·
follow-up questions · grounding guardrails · retrieval and faithfulness evaluation with a documented dataset ·
100+ automated tests.

> **Status of results:** retrieval and end-to-end answers have been measured with the real model on a small synthetic set
> (see [Evaluation](#evaluation)). Retrieval looks good (MRR@5 0.885, Recall@5 1.0). With the small LLM tested
> (Qwen2.5-1.5B) answers were often uncited or unfaithful, so no answer-quality claims are made.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> P[PDFProcessor<br/>PyMuPDF: text, metadata, pages]
    P --> C[Preprocessing + PaperChunker<br/>page-aware chunks]
    C --> E[Embedder<br/>MiniLM + disk cache]
    E --> V[(FAISS store<br/>+ metadata JSON)]
    Q[Question] --> R[Condense follow-up] --> RT[Retriever<br/>top-K, threshold, scope]
    V --> RT --> PR[Grounded prompt<br/>numbered passages]
    PR --> L[LLM<br/>HF Inference or local]
    L --> A[Answer + citations<br/>paper, page, passage]
    RT -. nothing relevant .-> N[Insufficient evidence<br/>LLM never called]
```

| Module (`rpis/`) | Responsibility |
|---|---|
| `config.py`, `logging_setup.py` | Environment-driven settings, validation, JSON logging |
| `pdf_processor.py`, `preprocessing.py` | Parsing, metadata, title heuristics, hyphenation repair, header/footer removal |
| `chunking.py` | Overlapping chunks with `doc_id`, `page_start`, `page_end` |
| `embeddings.py` | Sentence Transformer wrapper, normalization, batching, persistent cache |
| `vector_store.py` | FAISS `IndexIDMap2(IndexFlatIP)`, per-document add/remove, atomic persistence |
| `ingestion.py`, `registry.py` | PDF-to-index pipeline, content-hash duplicate detection, rollback on failure |
| `retriever.py` | Top-K retrieval, similarity threshold, optional keyword re-ranking |
| `llm.py` | Hugging Face Inference client (default) or local transformers model |
| `rag_pipeline.py` | Query condensation, prompt building, generation, citation validation |
| `evaluation.py` | Precision/Recall@K, MRR, nDCG, abstention, faithfulness, CLI |
| `services.py`, `ui.py`, `app/streamlit_app.py` | Wiring and the Streamlit interface |

## Quick start

Requires Python 3.11+ (developed on 3.12). No GPU needed.

```bash
git clone <https://github.com/fcbsoham/research-paper-intelligence-system> && cd research-paper-intelligence
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # then set HF_TOKEN (free: huggingface.co/settings/tokens)
pytest                                                  # tests need neither the model nor a token
streamlit run app/streamlit_app.py
```

The first run downloads the embedding model (about 90 MB). Without `HF_TOKEN` the library, search scope and evaluation
tab still work; chat is disabled with an explanatory message.

**Using the app:** upload one or more PDFs in the sidebar and click *Index uploaded papers*, optionally pick which papers
to search, tune top-K / minimum similarity, then ask questions in the *Chat* tab. Each answer lists its sources
(`Title, p. 3`) and an expander shows every retrieved passage with its similarity score. Follow-ups such as
"Why is that useful?" are rewritten into standalone search queries.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | none | Hugging Face token for hosted inference |
| `RPIS_LLM_PROVIDER` | `hf_inference` | `hf_inference` or `hf_local` (needs `pip install transformers torch`) |
| `RPIS_LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Any chat model your provider serves; availability on the free tier is not guaranteed |
| `RPIS_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Changing it requires rebuilding the index (the app detects a mismatch) |
| `RPIS_CHUNK_SIZE` / `RPIS_CHUNK_OVERLAP` | 1000 / 150 | Characters |
| `RPIS_TOP_K`, `RPIS_MIN_SCORE` | 5, 0.30 | Retrieval defaults (adjustable in the UI) |

## How grounding works

1. If no passage clears the similarity threshold, the LLM is **not called** and the app reports insufficient evidence.
2. The prompt allows only the numbered passages, requires `[n]` citations, and tells the model to answer
   `INSUFFICIENT_EVIDENCE` when the context is not enough. Passage text is declared untrusted (basic prompt-injection defence).
3. Citation markers pointing to passages that were not provided are removed, and answers with no citations are flagged.

Citations show *where* the model drew from. They do not prove that each claim is supported; that is what the
faithfulness metrics try to estimate.

## Evaluation

`eval/dataset.json` holds a small synthetic corpus with 20 answerable and 4 unanswerable questions and manual relevance
annotations. See [`eval/README.md`](eval/README.md) for metric definitions and limitations.

```bash
python -m rpis.evaluation retrieval            # P@K, R@K, MRR, nDCG, abstention
python -m rpis.evaluation sweep                # chunk size x keyword re-ranking weight
python -m rpis.evaluation answers --llm-judge  # end-to-end grounding with the configured LLM
```

| What | Status |
|---|---|
| Harness correctness (oracle embedder, hand-computed metrics, hallucinating vs faithful LLM stubs) | Tested |
| Retrieval with all-MiniLM-L6-v2, 20 questions | Measured: P@1 0.80, Recall@5 1.00, MRR@5 0.885 |
| Abstention threshold | Measured: 0.20 rejected 1 of 4 unanswerable questions; default raised to 0.30 (no loss on answerable, 2 of 4 rejected); 0.40 rejects all 4 but is fragile |
| Keyword re-ranking, chunk-size sweep | Measured: differences within noise; no change to defaults |
| End-to-end answers (Qwen2.5-1.5B run locally) | Measured twice. Prompt v1: 14 of 19 answers uncited, citation hit 0.21, several unfaithful. Prompt v2: 70% of answers cited, citation hit 0.60, 20/20 answered, 4/4 abstained; faithfulness unchanged within noise (heuristic 0.50, biased judge 0.71 with 3 failures) |

Numbers come from a 24-question synthetic set; see `eval/README.md` for details and caveats.

## Project layout

```
rpis/        application code            app/        Streamlit entry point
tests/       114 tests (pytest)          eval/       dataset, documentation, saved results
data/        runtime index (git-ignored) logs/       structured JSON logs (git-ignored)
```

## Testing

`pytest` runs without a GPU, a model download or network access: PDFs are generated on the fly, and a deterministic
test embedder and scripted LLM stand in for the real models. The suite covers parsing and chunk-to-page correctness,
FAISS results against brute-force NumPy, persistence and corruption handling, rollback on failure, the RAG guardrails,
HF client error mapping (mocked), Streamlit flows (`AppTest`) and the evaluation harness.
Not covered by automated tests: real model downloads, real LLM calls, the file-upload widget, and browser rendering.

## Limitations

- Answer quality depends heavily on the LLM: a 1.5B model skipped citations in most answers and sometimes contradicted the passages (see Evaluation); the default LLM may not be available on every free tier.
- Text extraction is tuned for simple layouts. Multi-column pages, equations, tables and figures can produce
  jumbled text, and header/footer and title heuristics may misfire on some papers. Scanned PDFs are detected but not OCR'd.
- Authors come only from PDF metadata.
- Exact (flat) FAISS search suits up to roughly 10^5 chunks; larger collections need an approximate index.
- Dehyphenation joins words split across lines, which can also merge genuine hyphenated compounds.
- With hosted inference, the question and retrieved passages are sent to Hugging Face; use `hf_local` for sensitive papers.
- Uploaded PDFs are not stored; only extracted chunks and vectors are kept in `data/index/`. Resetting the index means re-uploading.
- The built-in evaluation set is tiny and synthetic; its metrics are indicative, not a benchmark.

## Possible next steps

Run and publish the real evaluation; cross-encoder re-ranking; section-aware chunking (abstract, methods, references);
OCR for scanned papers; an approximate index for large libraries; streaming answers; a Docker image.
