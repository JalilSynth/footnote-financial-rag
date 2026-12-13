"""Evaluation harness.

Retrieval is scored against FinanceBench's gold evidence pages, so these numbers need no LLM
and no judge: a page is either the one the answer comes from or it is not.

Answer quality (see scoring.py) is scored with deterministic numeric matching where the gold
answer is a number, and with an LLM judge otherwise. Every metric gets a bootstrap confidence
interval, because 150 questions is small and a 2-point "improvement" is often noise.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .data import Question
from .lexicon import expand, rewrite
from .retrieval import NumericPrior, Retriever
from .router import Router

KS = (1, 3, 5, 10)


def ranked_pages(hits) -> list[tuple[str, int]]:
    seen, out = set(), []
    for h in hits:
        key = (h.chunk.doc_name, h.chunk.page)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def page_metrics(pages: Sequence[tuple[str, int]], gold: set[tuple[str, int]]) -> dict[str, float]:
    m = {}
    for k in KS:
        top = set(pages[:k])
        m[f"hit@{k}"] = float(bool(top & gold))
        m[f"recall@{k}"] = len(top & gold) / len(gold)
    rr = 0.0
    for r, p in enumerate(pages[:10], 1):
        if p in gold:
            rr = 1.0 / r
            break
    m["mrr@10"] = rr
    return m


def bootstrap_ci(x: Sequence[float], n: int = 2000, alpha: float = 0.05, seed: int = 0):
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, a.size, (n, a.size))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_p(a: Sequence[float], b: Sequence[float], n: int = 5000, seed: int = 0) -> float:
    """One-sided p-value that mean(b) > mean(a) is chance, by paired bootstrap of differences."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (n, d.size))].mean(axis=1)
    return float((means <= 0).mean())


ASKS_NUMBER = re.compile(
    r"usd|\$|million|billion|thousand|ratio|percent|%|margin|rate|how much|amount|cagr|round", re.IGNORECASE
)


@dataclass
class RetrievalConfig:
    name: str
    retriever: Retriever
    setting: str = "router"  # "shared" | "router" | "oracle"
    expand_query: bool = False
    strip: bool = False
    numeric_prior: float = 0.0
    depth: int = 50


@dataclass
class RetrievalResult:
    name: str
    setting: str
    per_question: list[dict] = field(default_factory=list)

    def mean(self, metric: str, subset: Callable[[dict], bool] | None = None) -> float:
        rows = [r for r in self.per_question if subset is None or subset(r)]
        return float(np.mean([r[metric] for r in rows])) if rows else float("nan")

    def summary(self) -> dict:
        out = {"name": self.name, "setting": self.setting, "n": len(self.per_question)}
        for k in KS:
            out[f"hit@{k}"] = self.mean(f"hit@{k}")
        out["recall@5"] = self.mean("recall@5")
        out["mrr@10"] = self.mean("mrr@10")
        lo, hi = bootstrap_ci([r["hit@5"] for r in self.per_question])
        out["hit@5_ci"] = [lo, hi]
        return out


def run_retrieval(cfg: RetrievalConfig, questions: Sequence[Question], router: Router | None) -> RetrievalResult:
    res = RetrievalResult(cfg.name, cfg.setting)
    prior = NumericPrior(cfg.retriever, alpha=cfg.numeric_prior) if cfg.numeric_prior else None
    for q in questions:
        if cfg.setting == "oracle":
            docs = sorted({e.doc_name for e in q.evidence})
        elif cfg.setting == "router":
            if router is None:
                raise ValueError("router setting needs a Router")
            docs = router.route(q.question).docs or None
        else:
            docs = None
        if cfg.expand_query and cfg.strip:
            query = rewrite(q.question)
        elif cfg.expand_query:
            query = expand(q.question)
        else:
            query = q.question
        r = prior if (prior and ASKS_NUMBER.search(q.question)) else cfg.retriever
        pages = ranked_pages(r.search(query, k=cfg.depth, docs=docs))
        row = {"id": q.id, "question_type": q.question_type, **page_metrics(pages, q.gold_pages)}
        row["top_pages"] = [f"{d}:{p}" for d, p in pages[:5]]
        res.per_question.append(row)
    return res


def router_accuracy(router: Router, questions: Sequence[Question]) -> dict:
    top1 = topn = found = 0
    misses = []
    for q in questions:
        r = router.route(q.question)
        gold = {e.doc_name for e in q.evidence}
        found += r.company is not None
        top1 += bool(r.docs[:1] and r.docs[0] in gold)
        ok = bool(set(r.docs) & gold)
        topn += ok
        if not ok:
            misses.append({"id": q.id, "question": q.question[:160], "gold": sorted(gold), "routed": r.docs})
    n = len(questions)
    return {"company_resolved": found / n, "top1": top1 / n, "top2": topn / n, "misses": misses}


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)))
