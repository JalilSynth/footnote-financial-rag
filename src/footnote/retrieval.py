"""Retrievers over chunks, all with the same interface and an optional document filter.

- BM25Retriever: bm25s (Lucene-style BM25), the strong lexical baseline.
- TfidfRetriever: word 1-2 gram TF-IDF with sublinear tf, cosine similarity.
- LsaRetriever: TF-IDF + truncated SVD. A dense retriever that needs no downloaded model.
- DenseRetriever: any embedding function (Ollama, an OpenAI-compatible endpoint, fastembed).
- HybridRetriever: reciprocal rank fusion of any retrievers.
- NumericPrior: reranks toward pages that look like financial statements.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    name = "base"

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self._doc_idx: dict[str, np.ndarray] = {}
        docs = np.array([c.doc_name for c in self.chunks])
        for d in np.unique(docs):
            self._doc_idx[str(d)] = np.flatnonzero(docs == d)

    def scores(self, query: str) -> np.ndarray:  # one score per chunk, higher is better
        raise NotImplementedError

    def candidates(self, docs: Sequence[str] | None) -> np.ndarray:
        if not docs:
            return np.arange(len(self.chunks))
        parts = [self._doc_idx[d] for d in docs if d in self._doc_idx]
        return np.concatenate(parts) if parts else np.array([], dtype=int)

    def search(self, query: str, k: int = 10, docs: Sequence[str] | None = None) -> list[Hit]:
        cand = self.candidates(docs)
        if cand.size == 0:
            return []
        s = self.scores(query)[cand]
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.chunks[int(cand[j])], float(s[j])) for j in order]


class _Cached(Retriever):
    """Caches the last query's score vector (search() asks for it twice)."""

    def __init__(self, chunks):
        super().__init__(chunks)
        self._last: tuple[str, np.ndarray] | None = None

    def scores(self, query: str) -> np.ndarray:
        if self._last and self._last[0] == query:
            return self._last[1]
        s = self._compute(query)
        self._last = (query, s)
        return s

    def _compute(self, query: str) -> np.ndarray:
        raise NotImplementedError


class BM25Retriever(_Cached):
    name = "bm25"

    def __init__(self, chunks, k1: float = 1.2, b: float = 0.75):
        super().__init__(chunks)
        import bm25s

        self._bm25 = bm25s.BM25(k1=k1, b=b)
        corpus_tokens = [tokenize(c.text) for c in self.chunks]
        vocab: dict[str, int] = {}
        ids = [[vocab.setdefault(t, len(vocab)) for t in doc] for doc in corpus_tokens]
        self._vocab = vocab
        self._bm25.index(bm25s.tokenization.Tokenized(ids=ids, vocab=vocab), show_progress=False)

    def _compute(self, query):
        toks = [t for t in tokenize(query) if t in self._vocab]
        if not toks:
            return np.zeros(len(self.chunks))
        return np.asarray(self._bm25.get_scores(toks), dtype=float)


class TfidfRetriever(_Cached):
    name = "tfidf"

    def __init__(self, chunks, ngram_range=(1, 2), min_df: int = 2, max_features: int | None = 400_000):
        super().__init__(chunks)
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=ngram_range,
            min_df=min_df, max_features=max_features, sublinear_tf=True, dtype=np.float32,
        )
        self.X = self.vec.fit_transform([c.text for c in self.chunks])

    def _compute(self, query):
        return np.asarray((self.X @ self.vec.transform([query]).T).todense()).ravel()


class LsaRetriever(_Cached):
    name = "lsa"

    def __init__(self, chunks, dim: int = 256, tfidf: TfidfRetriever | None = None, seed: int = 0):
        super().__init__(chunks)
        from sklearn.decomposition import TruncatedSVD

        self.tfidf = tfidf or TfidfRetriever(chunks, ngram_range=(1, 1))
        self.svd = TruncatedSVD(dim, random_state=seed)
        Z = self.svd.fit_transform(self.tfidf.X)
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def _compute(self, query):
        z = self.svd.transform(self.tfidf.vec.transform([query]))[0]
        return self.Z @ (z / (np.linalg.norm(z) + 1e-9))


class DenseRetriever(_Cached):
    """Embedding retriever. `embed` maps a list of strings to an (n, d) array.

    Embeddings are cached on disk keyed by a hash of the chunk texts and the model name, so the
    slow part (embedding 50k pages on a laptop) runs once.
    """

    name = "dense"

    def __init__(self, chunks, embed: Callable[[list[str]], np.ndarray], model: str = "custom",
                 cache_dir: Path | None = None, batch: int = 64, query_prefix: str = ""):
        super().__init__(chunks)
        self.embed, self.query_prefix = embed, query_prefix
        key = hashlib.sha1((model + "".join(c.id for c in self.chunks)).encode()).hexdigest()[:16]
        path = cache_dir / f"emb_{key}.npy" if cache_dir else None
        if path and path.exists():
            E = np.load(path)
        else:
            texts = [c.text for c in self.chunks]
            E = np.vstack([embed(texts[i : i + batch]) for i in range(0, len(texts), batch)])
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, E)
        self.E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    def _compute(self, query):
        q = self.embed([self.query_prefix + query])[0]
        return self.E @ (q / (np.linalg.norm(q) + 1e-9))


class HybridRetriever(Retriever):
    """Reciprocal rank fusion (Cormack et al., 2009) over the candidate set."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], k_rrf: int = 60, depth: int = 200):
        super().__init__(retrievers[0].chunks)
        self.retrievers, self.k_rrf, self.depth = list(retrievers), k_rrf, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query, k=10, docs=None):
        cand = self.candidates(docs)
        if cand.size == 0:
            return []
        fused: dict[int, float] = {}
        for r in self.retrievers:
            s = r.scores(query)[cand]
            for rank, j in enumerate(np.argsort(-s, kind="stable")[: self.depth]):
                i = int(cand[j])
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.k_rrf + rank + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], fused[i]) for i in top]


_NUM = re.compile(r"\(?\$?\d[\d,]*\.?\d*\)?")


def numeric_density(text: str) -> float:
    toks = text.split()
    return len(_NUM.findall(text)) / max(1, len(toks))


class NumericPrior(Retriever):
    """Rerank: score * (1 + alpha * numeric density), for questions that ask for a number.

    Financial-statement pages are dense tables of numbers; narrative pages that merely mention
    the metric are not. This is a one-parameter heuristic, tuned on nothing but kept honest by
    the ablation table.
    """

    name = "numprior"

    def __init__(self, base: Retriever, alpha: float = 1.0, pool: int = 50):
        super().__init__(base.chunks)
        self.base, self.alpha, self.pool = base, alpha, pool
        self.density = {c.id: numeric_density(c.text) for c in self.chunks}
        self.name = f"{base.name}+numprior"

    def search(self, query, k=10, docs=None):
        hits = self.base.search(query, k=self.pool, docs=docs)
        if not hits:
            return []
        ranks = np.arange(len(hits))
        base = 1.0 / (60 + ranks + 1)  # rank-based, so it composes with any base retriever
        dens = np.array([self.density[h.chunk.id] for h in hits])
        s = base * (1 + self.alpha * dens)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(hits[o].chunk, float(s[o])) for o in order]
