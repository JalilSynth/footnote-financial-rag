"""Chunking strategies. Every chunk remembers (doc_name, page) so answers can cite pages."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .ingest import Page


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_name: str
    page: int
    text: str


def by_page(pages: Iterable[Page], min_chars: int = 30) -> list[Chunk]:
    return [
        Chunk(f"{p.doc_name}:{p.page}", p.doc_name, p.page, p.text)
        for p in pages
        if len(p.text) >= min_chars
    ]


def by_window(pages: Iterable[Page], size: int = 220, overlap: int = 60) -> list[Chunk]:
    """Fixed word windows inside a page (windows never cross pages, so citations stay exact)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    out = []
    step = size - overlap
    for p in pages:
        words = p.text.split()
        if len(words) < 8:
            continue
        for k, start in enumerate(range(0, max(1, len(words) - overlap), step)):
            piece = " ".join(words[start : start + size])
            out.append(Chunk(f"{p.doc_name}:{p.page}:{k}", p.doc_name, p.page, piece))
    return out


STRATEGIES = {"page": by_page, "window": by_window}
