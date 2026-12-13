import pytest

from footnote.calculator import calculate
from footnote.chunking import by_window
from footnote.evals import bootstrap_ci, page_metrics, ranked_pages
from footnote.lexicon import expand, rewrite, strip_instructions
from footnote.retrieval import (
    BM25Retriever,
    HybridRetriever,
    LsaRetriever,
    NumericPrior,
    TfidfRetriever,
)
from footnote.router import Router
from footnote.scoring import citation_scores, is_numeric_answer, numbers_match


def test_calculator_basic_and_safe():
    assert calculate("(5363-4869)/4869*100") == pytest.approx(10.1458, rel=1e-4)
    assert calculate("1,200 - 900") == 300
    assert calculate("round(sqrt(16), 1)") == 4
    for bad in ["__import__('os')", "open('x')", "a+1", "2**1000", "[1,2]"]:
        with pytest.raises((ValueError, SyntaxError)):
            calculate(bad)


def test_numbers_match_units_and_percents():
    assert numbers_match("Capex was $1,577 million", "$1577.00")
    assert numbers_match("about $1.577 billion", "$1577.00")
    assert not numbers_match("$1,800 million", "$1577.00")
    assert numbers_match("The margin was 24.5%", "24.5%")
    assert numbers_match("24.6 percent", "24.5%")
    assert not numbers_match("26%", "24.5%")
    assert numbers_match("(12.3)", "-12.3")
    assert is_numeric_answer("$1577.00") and is_numeric_answer("24.5%")
    assert not is_numeric_answer("Yes. Boeing has categories over 20% of revenue, including services.")


def test_citation_scores_with_slack():
    gold = {("A", 10)}
    assert citation_scores(["A:10"], gold) == (1.0, 1.0)
    assert citation_scores(["A:11", "B:3"], gold) == (0.5, 1.0)
    assert citation_scores([], gold) == (0.0, 0.0)


def test_query_rewrite():
    q = "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the question by relying on the details shown in the cash flow statement."
    s = strip_instructions(q)
    assert "Give a response" not in s and "3M" in s
    assert "purchases of property plant and equipment" in rewrite(q)
    assert expand("hello world") == "hello world"


def test_router_resolves_company_year_and_quarter(mini):
    _, docs, _ = mini
    r = Router(docs)
    route = r.route("What was Acme's FY2021 capex?")
    assert route.company == "Acme" and route.docs[0] == "ACME_2021_10K"
    assert r.route("Acme capex").docs[0] == "ACME_2022_10K"  # latest 10-K by default
    assert r.route("unknown company question").docs == []


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever])
def test_retrievers_find_statement_page(mini, cls):
    _, _, chunks = mini
    ret = cls(chunks) if cls is BM25Retriever else cls(chunks, min_df=1)
    hits = ret.search(rewrite("Acme capex"), k=3, docs=["ACME_2022_10K"])
    assert hits[0].chunk.doc_name == "ACME_2022_10K" and hits[0].chunk.page == 2
    assert all(h.chunk.doc_name == "ACME_2022_10K" for h in hits)
    assert ret.search("anything", docs=["NOPE"]) == []


def test_hybrid_lsa_and_prior(mini):
    _, _, chunks = mini
    bm, tf = BM25Retriever(chunks), TfidfRetriever(chunks, min_df=1)
    hyb = HybridRetriever([bm, tf])
    assert hyb.search(rewrite("Acme capex"), k=1, docs=["ACME_2022_10K"])[0].chunk.page == 2
    lsa = LsaRetriever(chunks, dim=3, tfidf=tf)
    assert len(lsa.search("cash flows", k=2)) == 2
    pri = NumericPrior(hyb, alpha=5.0)
    assert pri.search("statement", k=1, docs=["ACME_2022_10K"])[0].chunk.page in (2, 3)


def test_page_metrics_and_ci(mini):
    _, _, chunks = mini
    hits = BM25Retriever(chunks).search(rewrite("Acme capex"), k=5, docs=["ACME_2022_10K"])
    m = page_metrics(ranked_pages(hits), {("ACME_2022_10K", 2)})
    assert m["hit@1"] == 1.0 and m["mrr@10"] == 1.0
    lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo < 0.5 < hi


def test_window_chunks_keep_pages(mini):
    pages, _, _ = mini
    w = by_window(pages, size=8, overlap=2)
    assert {c.doc_name for c in w} == {p.doc_name for p in pages}
    assert all(c.id.count(":") == 2 for c in w)
