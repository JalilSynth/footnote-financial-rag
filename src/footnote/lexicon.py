"""Financial query expansion.

Analysts ask for "capex"; 10-Ks print "Purchases of property, plant and equipment". Lexical
retrievers miss that unless the query is expanded with the line-item names that filings use.
This table is small, hand-written and auditable, which is the point: it is a cheap baseline
that any LLM query-rewriter has to beat.
"""

from __future__ import annotations

import re

EXPANSIONS: dict[str, str] = {
    r"\bcapex\b|capital expenditure": "purchases of property plant and equipment additions to property capital expenditures cash flows investing activities",
    r"\bppne\b|\bpp&e\b|fixed assets": "property plant and equipment net",
    r"asset turnover": "total net sales revenue total assets",
    r"capital.intensive": "purchases of property plant and equipment total assets property plant and equipment net",
    r"\bcogs\b|cost of goods sold": "cost of sales cost of revenue cost of products sold",
    r"\bebitda\b": "operating income depreciation and amortization",
    r"\bebit\b|operating income|operating margin": "operating income income from operations total net sales revenue",
    r"working capital": "total current assets total current liabilities balance sheet",
    r"quick ratio|current ratio|liquidity": "total current assets total current liabilities cash and cash equivalents receivables",
    r"free cash flow|\bfcf\b": "net cash provided by operating activities purchases of property plant and equipment",
    r"dividend": "dividends paid cash dividends declared per share",
    r"\broa\b|return on assets": "net income total assets",
    r"\broe\b|return on equity": "net income total shareholders equity",
    r"inventory turnover|days inventory|\bdio\b": "inventories cost of sales",
    r"receivable|\bdso\b": "accounts receivable net sales",
    r"payable|\bdpo\b": "accounts payable cost of sales",
    r"effective tax rate|tax rate": "provision for income taxes income before income taxes effective tax rate",
    r"\beps\b|earnings per share": "earnings per share diluted basic net income per share",
    r"debt|leverage": "long-term debt short-term borrowings current portion of long-term debt",
    r"interest coverage|interest expense": "interest expense operating income",
    r"gross margin|gross profit": "gross profit gross margin net sales cost of sales",
    r"net income|net profit|net earnings": "net income attributable consolidated statement of income",
    r"revenue|sales|top line": "total net sales revenues net revenue",
    r"depreciation|amortization|\bd&a\b": "depreciation and amortization cash flows operating activities",
    r"segment": "segment information reportable segments operating segments",
    r"restructuring": "restructuring charges severance",
    r"share repurchase|buyback": "repurchases of common stock treasury stock purchased",
    r"total assets|balance sheet": "consolidated balance sheet total assets total liabilities",
    r"cash flow": "consolidated statement of cash flows net cash provided by",
}


def expand(query: str) -> str:
    q = query.lower()
    extra = [terms for pat, terms in EXPANSIONS.items() if re.search(pat, q)]
    return query if not extra else query + " " + " ".join(extra)


# Formatting instructions carry no retrieval signal and add noisy terms ("units", "round").
_INSTRUCTIONS = [
    r"(give|provide) a response to the question[^.?]*[.?]",
    r"(answer|respond) in (units of )?[^.?]*[.?]",
    r"round(ed)? (your answer )?to [^.?]*[.?]",
    r"please (utilize|use|base)[^.?]*[.?]",
    r"(basing|base) your judg(e)?ments? (by|off of|on)[^,.]*",
    r"we need to calculate a reasonable approximation \(or exact number if possible\) of a financial metric\.",
    r"if (gross margins|.*?) (is|are) not a relevant metric[^.?]*[.?]",
    r"calculate what was asked by utilizing the line items clearly shown in[^.?]*[.?]",
]


def strip_instructions(query: str) -> str:
    q = query
    for pat in _INSTRUCTIONS:
        q = re.sub(pat, " ", q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip() or query


def rewrite(query: str) -> str:
    """Deterministic query rewrite: drop formatting instructions, then expand finance terms."""
    return expand(strip_instructions(query))
