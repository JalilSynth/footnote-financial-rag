"""Retrieval ablation on FinanceBench (150 questions, 360 filings, ~53k pages).

Writes reports/retrieval_ablation.{json,md} and reports/retrieval_ablation.png.
Usage: footnote ablation [--quick] [--corpus used]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from footnote import config
from footnote.chunking import by_page, by_window
from footnote.data import load_docs, load_questions
from footnote.evals import (
    RetrievalConfig,
    paired_bootstrap_p,
    router_accuracy,
    run_retrieval,
    save_json,
)
from footnote.ingest import load_pages
from footnote.retrieval import BM25Retriever, HybridRetriever, LsaRetriever, TfidfRetriever
from footnote.router import Router


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="footnote ablation")
    ap.add_argument("--quick", action="store_true", help="skip window chunking and LSA")
    ap.add_argument("--corpus", choices=["all", "used"], default="all",
                    help="'used' indexes only the filings the questions refer to (faster, for CI)")
    ap.add_argument("--name", default="retrieval_ablation", help="report file stem")
    args = ap.parse_args(argv)

    t0 = time.time()
    questions, docs = load_questions(), load_docs()
    router = Router(docs)
    pages = list(load_pages())
    if args.corpus == "used":
        used = {q.doc_name for q in questions} | {e.doc_name for q in questions for e in q.evidence}
        pages = [p for p in pages if p.doc_name in used]
        docs = {k: v for k, v in docs.items() if k in used}
        router = Router(docs)
    chunks = by_page(pages)
    print(f"{len(pages)} pages, {len(chunks)} page chunks, {len(docs)} filings")

    bm25 = BM25Retriever(chunks)
    tfidf = TfidfRetriever(chunks)
    hybrid = HybridRetriever([bm25, tfidf])
    print(f"indexed in {time.time() - t0:.0f}s")

    cfgs = [
        RetrievalConfig("BM25 · shared store", bm25, "shared"),
        RetrievalConfig("BM25 · routed", bm25, "router"),
        RetrievalConfig("TF-IDF · routed", tfidf, "router"),
        RetrievalConfig("Hybrid RRF · routed", hybrid, "router"),
        RetrievalConfig("BM25 + query rewrite · routed", bm25, "router", True, True),
        RetrievalConfig("Hybrid + query rewrite · routed", hybrid, "router", True, True),
        RetrievalConfig("Hybrid + rewrite + numeric prior · routed", hybrid, "router", True, True, 1.0),
        RetrievalConfig("Hybrid + rewrite + numeric prior · shared", hybrid, "shared", True, True, 1.0),
        RetrievalConfig("Hybrid + rewrite + numeric prior · oracle doc", hybrid, "oracle", True, True, 1.0),
    ]
    if not args.quick:
        lsa = LsaRetriever(chunks, tfidf=TfidfRetriever(chunks, ngram_range=(1, 1)))
        cfgs.insert(3, RetrievalConfig("LSA-256 (dense, no model) · routed", lsa, "router"))
        wchunks = by_window(pages)
        print(f"{len(wchunks)} window chunks")
        wbm25 = BM25Retriever(wchunks)
        wtfidf = TfidfRetriever(wchunks)
        whyb = HybridRetriever([wbm25, wtfidf])
        cfgs.append(RetrievalConfig("Windows 220w · Hybrid + rewrite + prior · routed", whyb, "router", True, True, 1.0))

    results = []
    for c in cfgs:
        t = time.time()
        r = run_retrieval(c, questions, router)
        s = r.summary()
        s["seconds"] = round(time.time() - t, 1)
        results.append((r, s))
        print(f"{s['name']:<58} hit@1 {s['hit@1']:.3f}  hit@5 {s['hit@5']:.3f}  mrr {s['mrr@10']:.3f}  ({s['seconds']}s)")

    base = next(r for r, s in results if s["name"] == "BM25 · routed")
    for r, s in results:
        s["p_vs_bm25_routed_hit5"] = paired_bootstrap_p(
            [x["hit@5"] for x in base.per_question], [x["hit@5"] for x in r.per_question]
        )
        for qt in ("metrics-generated", "domain-relevant", "novel-generated"):
            s[f"hit@5[{qt}]"] = r.mean("hit@5", lambda row, qt=qt: row["question_type"] == qt)

    racc = router_accuracy(router, questions)
    out = {
        "corpus": {"filings": len(docs), "pages": len(pages), "questions": len(questions)},
        "router": {k: v for k, v in racc.items() if k != "misses"},
        "router_misses": racc["misses"],
        "configs": [s for _, s in results],
        "per_question": {s["name"]: r.per_question for r, s in results},
    }
    config.REPORTS_DIR.mkdir(exist_ok=True)
    save_json(out, config.REPORTS_DIR / f"{args.name}.json")
    write_markdown(out, args.name)
    plot(out, args.name)
    print(f"done in {time.time() - t0:.0f}s")


def write_markdown(out: dict, name: str) -> None:
    c = out["corpus"]
    lines = [
        "# Retrieval ablation (FinanceBench open-source split)",
        "",
        f"Corpus: {c['filings']} filings, {c['pages']:,} pages. {c['questions']} questions with gold evidence pages.",
        "A hit means a gold evidence page is among the top-k distinct pages returned. 95% CI by bootstrap.",
        "",
        f"Router: company resolved {out['router']['company_resolved']:.0%}, gold filing ranked first "
        f"{out['router']['top1']:.0%}, in top 2 {out['router']['top2']:.0%}.",
        "",
        "| Configuration | Hit@1 | Hit@5 (95% CI) | Hit@10 | MRR@10 | p vs BM25 routed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in out["configs"]:
        lo, hi = s["hit@5_ci"]
        lines.append(
            f"| {s['name']} | {s['hit@1']:.3f} | {s['hit@5']:.3f} ({lo:.2f}–{hi:.2f}) | "
            f"{s['hit@10']:.3f} | {s['mrr@10']:.3f} | {s['p_vs_bm25_routed_hit5']:.3f} |"
        )
    lines += ["", "Hit@5 by question type:", "", "| Configuration | metrics | domain | novel |", "|---|---:|---:|---:|"]
    for s in out["configs"]:
        lines.append(
            f"| {s['name']} | {s['hit@5[metrics-generated]']:.3f} | {s['hit@5[domain-relevant]']:.3f} | {s['hit@5[novel-generated]']:.3f} |"
        )
    (config.REPORTS_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")


def plot(out: dict, name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = out["configs"]
    names = [s["name"] for s in cfgs][::-1]
    vals = np.array([s["hit@5"] for s in cfgs])[::-1]
    lo = vals - np.array([s["hit@5_ci"][0] for s in cfgs])[::-1]
    hi = np.array([s["hit@5_ci"][1] for s in cfgs])[::-1] - vals
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(names) + 1.2), dpi=150)
    ax.barh(names, vals, xerr=[lo, hi], color="#3b6ea8", ecolor="#888", capsize=3)
    for y, (v, h) in enumerate(zip(vals, hi, strict=True)):
        ax.text(v + h + 0.015, y, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Hit@5 (gold evidence page in top 5)")
    ax.set_title("FinanceBench retrieval, 150 questions, 95% bootstrap CI", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / f"{name}.png")


if __name__ == "__main__":
    main()
