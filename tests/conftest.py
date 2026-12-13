import pytest

from footnote.chunking import by_page
from footnote.data import DocInfo
from footnote.ingest import Page


@pytest.fixture
def mini():
    """A tiny two-company corpus with known answers."""
    pages = [
        Page(doc_name="ACME_2022_10K", page=0, text="Table of contents\nRisk factors\nFinancial statements"),
        Page(doc_name="ACME_2022_10K", page=1, text="Our business makes anvils and rockets for coyotes worldwide."),
        Page(doc_name="ACME_2022_10K", page=2, text="Consolidated Statement of Cash Flows (Millions)\nNet income 500 450\n"
             "Depreciation and amortization 120 110\nPurchases of property, plant and equipment (300) (250)\nNet cash provided by operating activities 800 700"),
        Page(doc_name="ACME_2022_10K", page=3, text="Consolidated Balance Sheet\nTotal current assets 1,200\nTotal current liabilities 900\nTotal assets 5,000"),
        Page(doc_name="ACME_2021_10K", page=0, text="Consolidated Statement of Cash Flows (Millions)\nPurchases of property, plant and equipment (250) (200)"),
        Page(doc_name="GLOBEX_2022_10K", page=0, text="Consolidated Statement of Cash Flows\nPurchases of property, plant and equipment (999)"),
        Page(doc_name="GLOBEX_2022_10K", page=1, text="Globex sells hammocks. Dividends paid 12 per share."),
    ]
    docs = {
        "ACME_2022_10K": DocInfo(doc_name="ACME_2022_10K", company="Acme", doc_type="10k", period=2022),
        "ACME_2021_10K": DocInfo(doc_name="ACME_2021_10K", company="Acme", doc_type="10k", period=2021),
        "GLOBEX_2022_10K": DocInfo(doc_name="GLOBEX_2022_10K", company="Globex", doc_type="10k", period=2022),
    }
    return pages, docs, by_page(pages, min_chars=10)
