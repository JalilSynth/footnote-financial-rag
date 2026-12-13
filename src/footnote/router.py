"""Filing router: which documents does a question refer to?

FinanceBench's own paper found that the "shared vector store" setting (one index for every
filing) was the hardest: retrieval drowns in near-identical pages from other companies and other
years. A deterministic router that resolves company, fiscal year and document type, then filters
the index, is the cheapest fix and is easy to evaluate: it is either right or wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import DocInfo

# Extra ways questions refer to companies, beyond the names in the metadata.
ALIASES: dict[str, list[str]] = {
    "3M": ["3m", "mmm"],
    "AES Corporation": ["aes"],
    "AMD": ["amd", "advanced micro devices"],
    "Activision Blizzard": ["activision"],
    "American Express": ["amex", "american express"],
    "American Water Works": ["american water"],
    "Best Buy": ["best buy"],
    "Block": ["block", "square"],
    "CVS Health": ["cvs"],
    "Coca-Cola": ["coca-cola", "coca cola", "coke"],
    "Foot Locker": ["foot locker", "footlocker"],
    "General Mills": ["general mills"],
    "JPMorgan": ["jpmorgan", "jp morgan", "jpm"],
    "Johnson & Johnson": ["johnson & johnson", "johnson and johnson", "j&j", "jnj"],
    "Kraft Heinz": ["kraft heinz", "kraft"],
    "Lockheed Martin": ["lockheed"],
    "MGM Resorts": ["mgm"],
    "McDonalds": ["mcdonald's", "mcdonalds", "mcdonald"],
    "PG&E Corporation": ["pg&e", "pacific gas"],
    "Paypal": ["paypal"],
    "Ulta Beauty": ["ulta"],
    "eBay": ["ebay"],
}

TYPE_HINTS = [
    (re.compile(r"\b8-?k\b", re.IGNORECASE), "8k"),
    (re.compile(r"\bearnings\b|guidance", re.IGNORECASE), "Earnings"),
    (re.compile(r"\b10-?q\b|q[1-4]\b|\bh1\b|quarter", re.IGNORECASE), "10q"),
]
YEAR = re.compile(r"(?<![0-9])(20[0-3]\d)(?![0-9])")
SHORT_YEAR = re.compile(r"\bfy'?([0-3]\d)\b", re.IGNORECASE)
QUARTER = re.compile(r"(?:\bq|(?<=\d)q)([1-4])\b|\b(h1)\b", re.IGNORECASE)
DOC_QUARTER = re.compile(r"(20\d\d)Q([1-4])", re.IGNORECASE)


@dataclass
class Route:
    company: str | None
    years: list[int]
    doc_type: str | None
    quarter: int | None = None
    docs: list[str] = field(default_factory=list)


class Router:
    def __init__(self, docs: dict[str, DocInfo]):
        self.docs = docs
        self.patterns: list[tuple[re.Pattern, str]] = []
        for company in sorted({d.company for d in docs.values()}):
            names = {company.lower(), *ALIASES.get(company, [])}
            for n in sorted(names, key=len, reverse=True):
                self.patterns.append((re.compile(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", re.IGNORECASE), company))

    def route(self, question: str, top_n: int = 2) -> Route:
        company = None
        for pat, name in self.patterns:
            if pat.search(question):
                company = name
                break
        years = {int(y) for y in YEAR.findall(question)}
        years |= {2000 + int(y) for y in SHORT_YEAR.findall(question)}
        years = sorted(years)
        doc_type = next((t for rx, t in TYPE_HINTS if rx.search(question)), None)
        qm = QUARTER.search(question)
        quarter = (int(qm.group(1)) if qm.group(1) else 2) if qm else None
        route = Route(company, years, doc_type, quarter)
        if company is None:
            return route
        cands = [d for d in self.docs.values() if d.company == company]
        if years:
            target_year = max(years)
        else:  # no year: latest filing of the requested type (10-K by default)
            want = doc_type or "10k"
            typed = [d.period for d in cands if d.doc_type.startswith(want)]
            target_year = max(typed or [d.period for d in cands])

        def score(d: DocInfo) -> tuple:
            m = DOC_QUARTER.search(d.doc_name)
            doc_q = int(m.group(2)) if m else None
            if doc_type == "Earnings":
                type_ok = d.doc_type == "Earnings"
            elif doc_type:
                type_ok = d.doc_type == doc_type
            else:
                type_ok = d.doc_type.startswith("10k")
            q_ok = (doc_q == quarter) if quarter else doc_q is None
            return (d.period == target_year, type_ok, q_ok, -abs(d.period - target_year), d.period)

        route.docs = [d.doc_name for d in sorted(cands, key=score, reverse=True)[:top_n]]
        return route
