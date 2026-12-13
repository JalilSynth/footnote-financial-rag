# Footnote

**Evaluation-first agentic RAG over SEC filings.** Ask a question about a 10-K, get an answer
that cites the exact page it came from, and know how often that is right, because every part
of the pipeline is measured against gold evidence.

![Retrieval ablation](reports/retrieval_ablation.png)

Most RAG demos show one good answer. Footnote shows the eval harness first: what each design
choice is worth, with confidence intervals, on a public benchmark with page-level ground truth,
and a CI gate that blocks a pull request if retrieval quality regresses.

## What's inside

| Piece | What it does |
|---|---|
| Ingestion | PyMuPDF with row reconstruction, so a statement line like `Purchases of PP&E (1,577) (1,373) (1,420)` stays on one line with its label. 360 filings, 53,399 pages in 30 s. |
| Filing router | Resolves company, fiscal year, quarter and filing type from the question and filters the index. Deterministic and separately scored. |
| Retrieval | BM25 (bm25s), TF-IDF, LSA (a dense retriever with no model download), any embedding model (Ollama, OpenAI-compatible), reciprocal rank fusion, a numeric-density prior for statement pages. |
| Query rewrite | Strips formatting instructions and maps analyst vocabulary to line items ("capex" → "purchases of property, plant and equipment"). A cheap, auditable baseline any LLM rewriter has to beat. |
| Agent | Tool-calling loop: `list_filings`, `search`, `read_page`, `calculate` (safe AST arithmetic), `final_answer` with citations, confidence and abstention. Citations to pages the model never saw are dropped and counted. |
| Single-shot RAG | The baseline the agent is compared with: top 5 pages, one call, JSON out. |
| LLM client | One OpenAI-compatible client for Ollama, Groq, OpenRouter, Gemini, vLLM. Record/replay cache, so evals, CI and the demo run without a key. |
| Scoring | Deterministic numeric matching (units, scale words, percents) for numeric answers; LLM judge with a fixed rubric for the rest; citation precision/recall; abstention, selective accuracy and confidently-wrong rate; bootstrap CIs and paired bootstrap tests. |
| Observability | OpenTelemetry GenAI semantic conventions (`gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.tool.name`). Spans always go to JSONL; set `OTEL_EXPORTER_OTLP_ENDPOINT` to send them to Phoenix, Langfuse or Jaeger. |
| CI gate | GitHub Actions downloads the benchmark, runs the retrieval eval and fails if Hit@5 drops below `evals/gate.json`. |
| Console | Streamlit app: retrieval explorer with gold-page markers (no LLM needed), replay of recorded agent runs, live mode, eval and trace views. |

## Results so far

Benchmark: [FinanceBench](https://github.com/patronus-ai/financebench) open-source split, 150
questions over 10-Ks, 10-Qs, 8-Ks and earnings releases of 40 US companies, each with the page
the answer comes from. Index: all 360 filings in the release (53,399 pages), which is the hard
"shared store" setting from the FinanceBench paper.

| Configuration | Hit@1 | Hit@5 (95% CI) | MRR@10 |
|---|---:|---:|---:|
| BM25, one index for all filings | 0.067 | 0.107 (0.06–0.16) | 0.084 |
| BM25, routed to the right filings | 0.073 | 0.187 (0.13–0.25) | 0.133 |
| LSA-256 (dense, no model), routed | 0.133 | 0.273 (0.21–0.35) | 0.192 |
| BM25 + query rewrite, routed | 0.127 | 0.393 (0.31–0.47) | 0.250 |
| Hybrid + rewrite, routed | 0.220 | 0.487 (0.41–0.57) | 0.337 |
| **Hybrid + rewrite + numeric prior, routed** | **0.213** | **0.587 (0.51–0.67)** | **0.380** |
| Same, without the router | 0.027 | 0.093 (0.05–0.14) | 0.055 |
| Same, with the gold filing given (upper bound for routing) | 0.407 | 0.693 (0.62–0.77) | 0.528 |

Full table with per-question-type slices: [reports/retrieval_ablation.md](reports/retrieval_ablation.md).

What the numbers say:

1. **Routing matters more than the retriever.** With one shared index, every configuration
   collapses (Hit@5 ≈ 0.1): near-identical statement pages from other years and companies win.
   The router alone (91% of questions get the gold filing in its top 2) is worth more than any
   retriever swap. This reproduces the FinanceBench paper's finding that shared vector stores
   fail, and shows a cheap fix.
2. **Vocabulary mismatch is the next bottleneck.** Questions say "capex", filings say
   "purchases of property, plant and equipment". The rewrite doubles BM25's Hit@5 (0.19 → 0.39,
   paired bootstrap p < 0.001).
3. **Numeric questions are nearly solved at the retrieval level** (Hit@5 0.98 on
   metrics-generated questions); open-ended "novel" questions are not (0.32). That is where the
   agent's ability to re-query and read more pages should pay off, and it is what the answer
   evals measure next.

## Answer quality (agent vs single-shot)

The harness is ready and tested with a scripted model; the numbers need a real LLM, which you
run locally or on a free tier:

```bash
# local, free: Ollama with a tool-calling model
ollama pull qwen3:8b
FOOTNOTE_PROVIDER=ollama footnote eval --answerer agent --judge
FOOTNOTE_PROVIDER=ollama footnote eval --answerer single --judge

# or a free hosted tier
FOOTNOTE_PROVIDER=groq GROQ_API_KEY=... footnote eval --answerer agent --judge --workers 2
```

Each run writes `runs/<answerer>_<model>.jsonl` (answers, citations, tool calls, tokens,
latency, labels) and `reports/answers_<...>.json` (accuracy with CI, selective accuracy,
citation precision/recall, confidently-wrong rate, cost). Commit `runs/llm_cache.json` and
anyone can replay the run with `FOOTNOTE_LLM_MODE=replay`, no key needed.

## Quick start

```bash
pip install -e ".[dev,app]"
footnote download        # FinanceBench questions + 360 filings (~670 MB)
footnote ingest          # PDFs -> data/pages.jsonl
footnote ablation        # retrieval ablation -> reports/ (~5 min on a laptop)
footnote ask "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"
streamlit run app/streamlit_app.py
pytest -q
```

## Project layout

```
src/footnote/
  data.py         FinanceBench loader and downloader
  ingest.py       PDF -> pages, with table-row reconstruction
  chunking.py     page and window chunkers (chunks never cross pages)
  router.py       company / year / quarter / filing-type resolution
  lexicon.py      instruction stripping and finance query expansion
  retrieval.py    BM25, TF-IDF, LSA, dense, hybrid RRF, numeric prior
  agent.py        tool-calling agent and single-shot RAG
  calculator.py   safe arithmetic tool
  llm.py          OpenAI-compatible client with record/replay
  scoring.py      numeric matching, LLM judge, citation scores
  evals.py        retrieval metrics, bootstrap CIs, paired tests
  answer_eval.py  end-to-end answer evaluation
  tracing.py      OpenTelemetry GenAI spans (JSONL + optional OTLP)
  gate.py         CI regression gate
app/streamlit_app.py
evals/gate.json
reports/
```

## Limitations, stated plainly

- The query-expansion table and router aliases were written with general finance knowledge,
  and a few entries were added after looking at retrieval failures on these same 150 questions.
  Treat the rewrite gains as optimistic until checked on held-out questions (FinanceBench's
  full set is not public; a second benchmark such as FinQA or DocFinQA is the next step).
- No neural embedding or reranker numbers yet: the dense and reranker slots exist
  (`DenseRetriever` takes any embedding function), but the environment this was built in could
  not download models. Adding `bge-m3` or `Qwen3-Embedding` via Ollama is a one-line change.
- 150 questions is small. That is why every metric has a confidence interval; differences
  inside the intervals are not claims.

## Data and license

Code: MIT. FinanceBench questions and annotations are © Patronus AI, released under
CC BY-NC 4.0; the filings are public SEC documents. Data is downloaded at run time, not
redistributed here.
