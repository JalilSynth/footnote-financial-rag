"""PDF -> page records. One JSON line per page: {doc_name, page, text}.

Pages are the unit of evidence in FinanceBench, so every chunk keeps its page number and every
answer can cite one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from . import config


class Page(BaseModel):
    doc_name: str
    page: int
    text: str


_WS = re.compile(r"[ \t ]+")


def clean(text: str) -> str:
    text = _WS.sub(" ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def rows_text(page, y_tol: float = 2.5) -> str:
    """Rebuild visual rows from word boxes.

    PyMuPDF's plain text mode emits one table cell per line, so a statement row like
    "Purchases of PP&E (1,577) (1,373) (1,420)" becomes four lines and the numbers lose their
    label. Grouping words by vertical centre keeps each table row on one line, which helps both
    lexical retrieval and the LLM reading the page.
    """
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, word_no
    rows: list[list] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc = (w[1] + w[3]) / 2
        if rows and abs(rows[-1][0] - yc) <= y_tol:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    return "\n".join(" ".join(x[4] for x in sorted(r[1], key=lambda w: w[0])) for r in rows)


def parse_pdf(path: Path, mode: str = "rows") -> list[Page]:
    import pymupdf

    doc_name = path.stem
    pages = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf):
            raw = rows_text(page) if mode == "rows" else page.get_text("text")
            pages.append(Page(doc_name=doc_name, page=i, text=clean(raw)))
    return pages


def ingest(pdf_dir: Path = config.PDF_DIR, out: Path = config.PAGES_PATH, workers: int = 4) -> int:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with ProcessPoolExecutor(workers) as pool, out.open("w") as f:
        for pages in pool.map(parse_pdf, pdfs):
            for p in pages:
                f.write(p.model_dump_json() + "\n")
                n += 1
    return n


def load_pages(path: Path = config.PAGES_PATH) -> Iterator[Page]:
    with path.open() as f:
        for line in f:
            yield Page(**json.loads(line))
