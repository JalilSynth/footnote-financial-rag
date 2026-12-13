"""FinanceBench loader.

FinanceBench (Islam et al., 2023, Patronus AI) is an open benchmark of 150 questions about
public-company filings (10-K, 10-Q, 8-K, earnings releases). Each question has a gold answer
and gold evidence: the document and the page the answer comes from. That page-level evidence is
what makes retrieval measurable here, not just "does the answer look right".
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from pydantic import BaseModel

from . import config


class Evidence(BaseModel):
    doc_name: str
    page: int  # 0-indexed, as in FinanceBench and PyMuPDF
    text: str


class Question(BaseModel):
    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    reasoning: str | None = None
    justification: str | None = None
    evidence: list[Evidence]

    @property
    def gold_pages(self) -> set[tuple[str, int]]:
        return {(e.doc_name, e.page) for e in self.evidence}


class DocInfo(BaseModel):
    doc_name: str
    company: str
    sector: str | None = None
    doc_type: str
    period: int


def _get(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
        tmp.rename(dest)
    return dest


def download(raw_dir: Path = config.RAW_DIR, workers: int = 8) -> None:
    """Fetch the question file, document metadata and the PDFs the questions use."""
    for name in (config.QUESTIONS_FILE, config.DOCS_FILE):
        _get(f"{config.FINANCEBENCH_RAW}/data/{name}", raw_dir / name)
    docs = sorted({q.doc_name for q in load_questions(raw_dir)})
    pdf_dir = raw_dir / "pdfs"

    def fetch(doc: str) -> Path:
        return _get(f"{config.FINANCEBENCH_RAW}/pdfs/{doc}.pdf", pdf_dir / f"{doc}.pdf")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, docs))


def load_questions(raw_dir: Path = config.RAW_DIR) -> list[Question]:
    out = []
    with (raw_dir / config.QUESTIONS_FILE).open() as f:
        for line in f:
            r = json.loads(line)
            out.append(
                Question(
                    id=r["financebench_id"],
                    company=r["company"],
                    doc_name=r["doc_name"],
                    question=r["question"],
                    answer=r["answer"],
                    question_type=r["question_type"],
                    reasoning=r.get("question_reasoning"),
                    justification=r.get("justification"),
                    evidence=[
                        Evidence(
                            doc_name=e["doc_name"],
                            page=int(e["evidence_page_num"]),
                            text=e["evidence_text"],
                        )
                        for e in r["evidence"]
                    ],
                )
            )
    return out


def load_docs(raw_dir: Path = config.RAW_DIR) -> dict[str, DocInfo]:
    out = {}
    with (raw_dir / config.DOCS_FILE).open() as f:
        for line in f:
            r = json.loads(line)
            out[r["doc_name"]] = DocInfo(
                doc_name=r["doc_name"],
                company=r["company"],
                sector=r.get("gics_sector"),
                doc_type=r["doc_type"],
                period=int(r["doc_period"]),
            )
    return out
