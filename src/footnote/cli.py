"""footnote CLI.

  footnote download              # FinanceBench questions + 360 filings (~670 MB)
  footnote ingest                # PDFs -> data/pages.jsonl
  footnote ablation [--quick]    # retrieval ablation -> reports/
  footnote ask "question" [--agent|--single]
  footnote eval --answerer agent --limit 150 [--judge]
  footnote gate reports/retrieval_ablation.json evals/gate.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time

from . import config


def load_stack(corpus: str = "all"):
    """Pages, docs and a hybrid retriever, cached to data/index_<corpus>.pkl."""
    from .chunking import by_page
    from .data import load_docs, load_questions
    from .ingest import load_pages
    from .retrieval import BM25Retriever, HybridRetriever, TfidfRetriever

    docs = load_docs()
    pages = list(load_pages())
    if corpus == "used":
        qs = load_questions()
        used = {q.doc_name for q in qs} | {e.doc_name for q in qs for e in q.evidence}
        pages = [p for p in pages if p.doc_name in used]
        docs = {k: v for k, v in docs.items() if k in used}
    cache = config.DATA_DIR / f"index_{corpus}.pkl"
    if cache.exists():
        retriever = pickle.loads(cache.read_bytes())
    else:
        chunks = by_page(pages)
        retriever = HybridRetriever([BM25Retriever(chunks), TfidfRetriever(chunks)])
        cache.write_bytes(pickle.dumps(retriever))
    return pages, docs, retriever


def make_answerer(kind: str, pages, docs, retriever, llm=None):
    from .agent import FilingAgent, SingleShotRAG, build_toolbox
    from .llm import LLM

    llm = llm or LLM()
    tb = build_toolbox(pages, docs, retriever)
    return FilingAgent(llm, tb) if kind == "agent" else SingleShotRAG(llm, tb)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["ablation"]:  # its own argparse, see footnote.ablation
        from .ablation import main as ablation_main

        ablation_main(argv[1:])
        return 0
    ap = argparse.ArgumentParser(prog="footnote")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    sub.add_parser("ingest")
    sub.add_parser("ablation", help="retrieval ablation (see footnote ablation --help)")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--answerer", choices=["agent", "single"], default="agent")
    ask.add_argument("--corpus", choices=["all", "used"], default="all")
    ev = sub.add_parser("eval")
    ev.add_argument("--answerer", choices=["agent", "single"], default="agent")
    ev.add_argument("--limit", type=int, default=150)
    ev.add_argument("--judge", action="store_true", help="LLM-judge the non-numeric answers")
    ev.add_argument("--workers", type=int, default=1)
    ev.add_argument("--corpus", choices=["all", "used"], default="all")
    ev.add_argument("--name", default=None)
    g = sub.add_parser("gate")
    g.add_argument("report")
    g.add_argument("thresholds")
    args = ap.parse_args(argv)

    if args.cmd == "download":
        from .data import download

        download()
    elif args.cmd == "ingest":
        from .ingest import ingest

        print(f"{ingest()} pages written to {config.PAGES_PATH}")
    elif args.cmd == "ask":
        pages, docs, retriever = load_stack(args.corpus)
        a = make_answerer(args.answerer, pages, docs, retriever)
        t = time.time()
        ans = a.run(args.question)
        print(json.dumps(ans.model_dump(), indent=2, default=str))
        print(f"({time.time() - t:.1f}s)", file=sys.stderr)
    elif args.cmd == "eval":
        from .answer_eval import run, summarize
        from .data import load_questions
        from .evals import save_json
        from .llm import LLM

        pages, docs, retriever = load_stack(args.corpus)
        llm = LLM()
        name = args.name or f"{args.answerer}_{llm.model.replace('/', '_').replace(':', '_')}"
        qs = load_questions()[: args.limit]
        rows = run(lambda: make_answerer(args.answerer, pages, docs, retriever, llm), qs,
                   config.RUNS_DIR / f"{name}.jsonl", judge_llm=llm if args.judge else None, workers=args.workers)
        summary = summarize(rows)
        summary.update({"answerer": args.answerer, "model": llm.label})
        save_json({"summary": summary}, config.REPORTS_DIR / f"answers_{name}.json")
        print(json.dumps(summary, indent=2))
    elif args.cmd == "gate":
        from .gate import main as gate_main

        return gate_main(args.report, args.thresholds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
