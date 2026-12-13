"""Answer scoring.

1. Numeric questions (gold answer is a number): deterministic match with tolerance, after
   normalising scale words (thousand/million/billion) and percent signs. No judge involved.
2. Everything else: an LLM judge with a fixed rubric, run through the same replayable client.
3. Citations: precision and recall against the gold evidence pages; a citation counts if it is
   the gold page or an adjacent one (statements often span two pages).
4. Abstention is scored separately: an abstention is never "correct", but it is better than a
   confident wrong answer, which is what the selective-accuracy metrics capture.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import LLM

SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mm": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9}
NUM = re.compile(
    r"(?P<neg>-|\()?\$?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?(?P<pct>%|percent)?\s?(?P<scale>thousand|million|billion|bn|mm)?\b",
    re.IGNORECASE,
)


@dataclass
class Number:
    value: float
    percent: bool
    scale: float | None


def parse_numbers(text: str) -> list[Number]:
    out = []
    for m in NUM.finditer(text or ""):
        v = float(m.group("num").replace(",", ""))
        if m.group("neg"):
            v = -v
        sc = m.group("scale")
        out.append(Number(v, bool(m.group("pct")), SCALE[sc.lower()] if sc else None))
    return out


def is_numeric_answer(gold: str) -> bool:
    g = gold.strip()
    return len(g) <= 40 and bool(re.match(r"^[-($]?\s?\$?\d", g))


def numbers_match(pred: str, gold: str, rel_tol: float = 0.01, pct_abs_tol: float = 0.15) -> bool:
    golds = parse_numbers(gold)
    if not golds:
        return False
    g = golds[0]
    for p in parse_numbers(pred):
        if g.percent or p.percent:
            if abs(p.value - g.value) <= pct_abs_tol:
                return True
            continue
        gv, pv = g.value, p.value
        if g.scale and p.scale:  # both explicit: compare in base units
            gv, pv = gv * g.scale, pv * p.scale
        elif p.scale and not g.scale:  # gold is in the question's unit (usually millions)
            pv = pv * p.scale / 1e6
        if gv == 0:
            if abs(pv) < 1e-9:
                return True
        elif abs(pv - gv) / abs(gv) <= rel_tol:
            return True
    return False


def citation_scores(cited: list[str], gold_pages: set[tuple[str, int]], slack: int = 1) -> tuple[float, float]:
    """(precision, recall). A citation matches a gold page within +/- slack pages of the same doc."""
    parsed = []
    for c in cited:
        m = re.match(r"^(.+):(\d+)$", c)
        if m:
            parsed.append((m.group(1), int(m.group(2))))
    if not parsed:
        return (0.0, 0.0)

    def near(a, b):
        return a[0] == b[0] and abs(a[1] - b[1]) <= slack

    prec = sum(any(near(c, g) for g in gold_pages) for c in parsed) / len(parsed)
    rec = sum(any(near(c, g) for c in parsed) for g in gold_pages) / len(gold_pages)
    return (prec, rec)


JUDGE_SYSTEM = """You grade answers to financial questions against a reference answer.
Labels:
- "correct": same conclusion and the key figures agree with the reference (small rounding differences are fine).
- "partial": right direction or right figures but incomplete, or one of several parts wrong.
- "incorrect": contradicts the reference, wrong figures, or answers a different question.
- "refusal": declines to answer or says the information is unavailable.
Return JSON: {"label": "...", "reason": "<one sentence>"}"""


def judge(llm: LLM, question: str, reference: str, answer: str) -> dict:
    msg = [{"role": "system", "content": JUDGE_SYSTEM},
           {"role": "user", "content": f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {answer}"}]
    resp = llm.chat(msg, json_mode=True)
    try:
        txt = re.sub(r"<think>.*?</think>", "", resp.content or "", flags=re.DOTALL)
        data = json.loads(re.search(r"\{.*\}", txt, re.DOTALL).group(0))
        label = data.get("label", "incorrect")
        return {"label": label if label in {"correct", "partial", "incorrect", "refusal"} else "incorrect",
                "reason": data.get("reason", "")}
    except (AttributeError, json.JSONDecodeError):
        return {"label": "incorrect", "reason": "judge output unparseable"}
