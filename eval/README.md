# Evaluation

## Dataset (`dataset.json`, version 1)
- **Corpus:** 4 short *synthetic* texts written for this project (dense retrieval, self-attention, regularization,
  CNNs), about 1,000 words in total. They are not real papers. Each is rendered to a real 2-page PDF at evaluation time,
  so the whole extraction -> chunking -> embedding -> retrieval path is exercised.
- **Questions:** 20 answerable questions, written as paraphrases (not copied wording), plus 4 unanswerable questions
  (absent topics or off-topic) used to test abstention.
- **Relevance judgments (manual):** each answerable question has an `evidence` phrase. A retrieved chunk is
  *relevant* when it contains that phrase (case/whitespace-insensitive). `tests/test_evaluation.py` verifies every phrase
  occurs exactly once in the text extracted from the rendered PDFs.
- **Graded relevance for nDCG:** 2 = chunk contains the evidence, 1 = other chunk of the right paper, 0 = anything else.

## Metrics
| Metric | Definition |
|---|---|
| Precision@K | relevant chunks in top-K / K. With one evidence phrase per question the ceiling is about 1/K |
| Recall@K | evidence phrases found in the top-K chunks / evidence phrases |
| MRR@K | mean of 1 / rank of the first relevant chunk (0 if none in top-K) |
| nDCG@K | graded relevance (above), normalized by the ideal ranking |
| Paper hit@K | any top-K chunk comes from the correct paper |
| Abstention | share of unanswerable questions whose best similarity is below `min_score`; share of answerable ones that pass it |
| Faithfulness (heuristic) | share of answer sentences whose content words (>= 60%) appear in the retrieved passages; a lexical proxy |
| Faithfulness (LLM judge) | optional (`--llm-judge`): the configured LLM labels each sentence supported or unsupported |
| Citation hit rate | answered questions whose cited passages contain the evidence |

## How to run (real models, on your machine)
```bash
python -m rpis.evaluation retrieval          # P@K, R@K, MRR, nDCG, abstention -> eval/results/retrieval_latest.{json,png}
python -m rpis.evaluation sweep              # chunk size x keyword re-ranking weight at K=5
python -m rpis.evaluation answers --llm-judge  # end-to-end (needs HF_TOKEN) -> eval/results/answers_latest.json
```
The Streamlit **Evaluation** tab runs the retrieval evaluation with the loaded embedder and shows the saved report.

## Results
### Measured with the real model (all-MiniLM-L6-v2)
Run by the project owner on Windows with Python 3.13 on 1 Dec 2026; the numbers below were copied from the console output of
`python -m rpis.evaluation retrieval|sweep|answers --llm-judge`. Chunk size 350, overlap 50 (24 chunks), keyword weight 0,
min similarity 0.20, 20 answerable + 4 unanswerable questions.

| K | P@K | R@K | MRR | nDCG | Paper hit |
|---|---|---|---|---|---|
| 1 | 0.800 | 0.800 | 0.800 | 0.833 | 0.900 |
| 3 | 0.317 | 0.950 | 0.875 | 0.815 | 1.000 |
| 5 | 0.200 | 1.000 | 0.885 | 0.759 | 1.000 |
| 10 | 0.100 | 1.000 | 0.885 | 0.757 | 1.000 |

P@K is capped at 1/K here (one evidence chunk per question), so P@5 = 0.200 means the evidence was always in the top 5.

**Abstention.** At the original default (min similarity 0.20) all answerable questions passed but only 1 of 4 unanswerable
ones was rejected. Threshold table from a second run:

| min similarity | answerable kept | unanswerable rejected |
|---|---|---|
| 0.20 | 1.00 | 0.25 |
| 0.25 | 1.00 | 0.25 |
| 0.30 | 1.00 | 0.50 |
| 0.35 | 1.00 | 0.50 |
| 0.40 | 0.95 | 1.00 |
| 0.45 / 0.50 | 0.95 | 1.00 |

Best-match similarities from the run log: unanswerable questions scored 0.354, 0.288, 0.063 and 0.386; the lowest answerable
question scored 0.355. The two groups overlap (0.386 > 0.355): the two unanswerable questions about optimizers and RLHF are
on-topic for an ML corpus, so no threshold separates this set perfectly. 0.40 happens to reject all four but sits only 0.014
above the highest unanswerable score and drops one real question; with 4 negatives that is too fragile to adopt. The default
was therefore raised from 0.20 to **0.30** (no loss on answerable questions, twice the rejections); the LLM's own
`INSUFFICIENT_EVIDENCE` refusal is the second line of defence. The threshold depends on the embedding model and the corpus,
so re-check it on real papers.

**Chunk size x keyword re-ranking (K=5, MRR@5 / nDCG@5):**

| Chunk size (corpus chunks) | lex 0.0 | lex 0.2 |
|---|---|---|
| 250 (42) | 0.760 / 0.726 | 0.787 / 0.738 |
| 350 (24) | 0.885 / 0.759 | 0.912 / 0.768 |
| 600 (14) | 0.950 / 0.833 | 1.000 / 0.852 |
| 1000 (8) | 0.975 / 0.935 | 0.975 / 0.928 |

Reading these cautiously: keyword re-ranking changed MRR@5 by at most 0.05, and one question moving one rank changes MRR by
about 0.025 on 20 questions, so the effect is within noise; the default weight stays 0. Chunk sizes should not be compared
directly: larger chunks also mean far fewer chunks in this tiny corpus (8 vs 42), which makes "find the right chunk" easier
by construction. Use real papers before choosing a chunk size.

**End-to-end answers.** Generator and judge: `Qwen/Qwen2.5-1.5B-Instruct` (recorded in `answers_latest.json`; a small model,
so these results should not be assumed to carry over to larger ones). Run 1 used prompt version 1, K=5, min similarity 0.20 (table below).

| Metric | Value |
|---|---|
| Answered (answerable questions) | 0.95 (19 of 20) |
| Abstained (unanswerable questions) | 1.00 (4 of 4) |
| Context recall (evidence in the passages given to the LLM) | 1.00 |
| Citation hit rate (cited passages contain the evidence) | 0.21 (4 of 19 answers) |
| Faithfulness, heuristic (lexical proxy) | 0.41 |
| Faithfulness, LLM judge (same 1.5B model) | 0.74, but only 15 of 19 answers judged |

What reading the 19 answers showed:
- **Citations are mostly missing, not mostly wrong.** Only 5 of 19 answers contain any `[n]` marker (q01, q06, q09, q15, q17);
  4 of those 5 cite a passage with the evidence. The model largely ignored the citation instruction, so the 0.21 measures
  instruction-following rather than attribution accuracy. (q09 "cites" all five passages while summarizing each, which counts as
  a hit by accident.)
- **Some answers are genuinely unfaithful or wrong**, and the heuristic is right to flag them: q06 invents reasons (key size vs.
  query size, exploding gradients) not in the passages; q11 reverses the overfitting signal (says training loss increases);
  q12 says dropout zeroes activations at inference, contradicting the passage; q09 summarizes five unrelated passages after the
  correct one ranked second; q18 adds unsupported detail.
- **The heuristic also has false negatives on honest paraphrase** (q05, q08 score 0.0 although they restate the passage), so it
  understates faithfulness for paraphrasing models.
- **The 0.74 judge score is biased upward.** The 4 unparseable judge outputs are q06, q09, q12 and q18, which are exactly the
  long or unfaithful answers (their heuristic scores average 0.08). On the 15 answers both metrics scored, the heuristic
  averages 0.49 vs the judge's 0.74. A 1.5B model is a weak judge of its own output.
- **One over-abstention:** q07 was declined although the evidence was in the context (context recall 1.00).
- Retrieval itself worked: q09 is the only case where the wrong paper's chunk ranked first (similarity 0.355).

Changes made in response (to be re-measured, not yet validated): prompt version 2 (demands a citation on every sentence, adds a
format example, limits length, ignores irrelevant passages); answers with no citations now show the closest retrieved
passages, clearly labelled as unconfirmed; the judge parser accepts prose verdicts when the count is exact; `--judge-model`
lets a stronger model judge; the summary adds `n_judged`, `faithfulness_heuristic_on_judged`, `answers_without_citations_rate`
and the prompt version.

**Run 2: prompt version 2, same 1.5B generator and judge (run locally on CPU), min similarity 0.30**
(console summary of the owner's run; the per-question file was not reviewed).

| Metric | Run 1 (prompt v1, min 0.20) | Run 2 (prompt v2, min 0.30) |
|---|---|---|
| Answered (answerable) | 0.95 | 1.00 |
| Abstained (unanswerable) | 1.00 | 1.00 |
| Context recall | 1.00 | 1.00 |
| Answers without any citation marker | 14 of 19 (74%) | 0.30 (6 of 20) |
| Citation hit rate | 0.21 | 0.60 |
| Faithfulness, heuristic | 0.41 | 0.50 |
| Faithfulness, LLM judge (answers judged) | 0.74 (15) | 0.71 (17) |
| Heuristic on the same judged answers | 0.49 | 0.53 |

What this does and does not show:
- **Citation behaviour improved substantially**: 70% of answers now carry markers (was 26%), and 12 of those 14 cite a passage that
  contains the evidence. The change is large relative to run-to-run noise on 20 questions.
- **Faithfulness did not clearly change.** 0.41 to 0.50 (heuristic) and 0.74 to 0.71 (judge) are within what a crude metric and 20
  answers can fluctuate; no improvement is claimed. The judge/heuristic gap on the same answers narrowed (0.25 to 0.18) but remains.
- **Prompt and threshold changed together.** Raising min similarity to 0.30 also gives the LLM fewer irrelevant passages (the log
  shows 1 to 5 passages per question), which may itself reduce rambling. To isolate the prompt's effect, run
  `python -m rpis.evaluation answers --llm-judge --min-score 0.20`.
- **End-to-end abstention works through two layers.** Retrieval returned nothing for u02 and u03 (similarities 0.288 and 0.063), but
  returned passages for u01 and u04 (0.354 and 0.386); the model still answered `INSUFFICIENT_EVIDENCE` for both. All four were declined.
- **The judge still fails on 3 of 20 answers** (q06, q11, q12). Logged raw outputs were `[]\n[]\n[]\n[]\n[]`, `[]\n[]` and `[false,true]`:
  empty or wrong-length verdict lists from a 1.5B model. These failures hit q06 and q12 in run 1 too, and those answers were
  unfaithful then, so the upward-bias concern applies again (run 2's answer texts were not inspected). The judge now receives the
  sentence count and gets one corrective retry (not yet re-measured).
- Single run per setting with a sampled model (temperature 0.1): treat each number as one observation.

Next steps: (1) `python -m rpis.evaluation answers --llm-judge --min-score 0.20` to separate prompt from threshold;
(2) a stronger judge, e.g. `python -m rpis.evaluation answers --llm-judge --judge-provider hf_inference --judge-model <large chat model>`
(needs `HF_TOKEN`; the judge runs on Hugging Face while generation stays local; note `--judge-model` needs a model id after it);
(3) a stronger generator if you can run one.

### Measured with a stand-in embedder (`eval/results/standin_hashing_baseline.json`; harness check only)
Embedder: a bag-of-words hashing function used only in tests (`tests/fakes.py`), 256 dimensions. It validates that the harness
works; it is **not** the system's embedding model. Chunk size 350 / overlap 50 (24 chunks), keyword weight 0:

| K | P@K | R@K | MRR | nDCG | Paper hit |
|---|---|---|---|---|---|
| 1 | 0.550 | 0.550 | 0.550 | 0.600 | 0.700 |
| 3 | 0.267 | 0.800 | 0.667 | 0.616 | 0.950 |
| 5 | 0.190 | 0.950 | 0.702 | 0.580 | 1.000 |
| 10 | 0.095 | 0.950 | 0.702 | 0.612 | 1.000 |

Abstention at min similarity 0.20: 0% of unanswerable questions rejected (the stand-in embeds stopwords, so
similarities are not discriminative); 95% of answerable questions pass.

Stand-in sweep (K=5; `lex` = keyword re-ranking weight): keyword re-ranking raised MRR@5 in every chunk-size setting
(e.g. 0.70 -> 0.86 at chunk 350). This is expected for a pure bag-of-words embedder and **does not show that keyword
re-ranking helps with MiniLM**; that is why the app's default weight stays 0 until the real sweep says otherwise.

### Harness validation (unit tests, not results)
An oracle embedder (cheats by embedding the evidence phrase) yields P@1 = MRR = Recall = 1.0 and 100% abstention on
unanswerable questions; a hallucinating LLM scores 0.0 on heuristic faithfulness; a faithful extractive LLM scores 1.0.

## Limitations
- 24 questions on a ~25-chunk corpus: Recall@K saturates quickly at K >= 5, so MRR and P@1 are the discriminating metrics,
  and differences of a few points are noise. Add real papers and questions to `dataset.json` for a serious benchmark.
- Evidence is a single phrase; a chunk that answers the question without that phrase counts as non-relevant.
- Heuristic faithfulness cannot detect negation, wrong numbers or paraphrased unsupported claims; LLM-judge scores depend on the judge model.
- The corpus and questions were written by the same author, so style overlap can flatter retrieval.
