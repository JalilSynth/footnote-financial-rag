"""End-to-end answer evaluation: run an answerer over FinanceBench and score it.

Per question we log the answer, citations, tool calls, tokens and latency to runs/<name>.jsonl,
then aggregate with bootstrap CIs and slices by question type.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import Question
from .evals import bootstrap_ci
from .llm import LLM, ReplayMiss
from .scoring import citation_scores, is_numeric_answer, judge, numbers_match


def score_one(q: Question, ans, judge_llm: LLM | None) -> dict:
    row = {"id": q.id, "question_type": q.question_type, "question": q.question, "gold": q.answer,
           **ans.model_dump(exclude={"tool_calls"}), "n_tool_calls": len(ans.tool_calls)}
    numeric = is_numeric_answer(q.answer)
    row["numeric"] = numeric
    if ans.abstained:
        row["label"], row["reason"] = "refusal", "abstained"
    elif numeric:
        row["label"] = "correct" if numbers_match(ans.answer, q.answer) else "incorrect"
        row["reason"] = "numeric match" if row["label"] == "correct" else "numeric mismatch"
    elif judge_llm is not None:
        j = judge(judge_llm, q.question, q.answer, ans.answer)
        row["label"], row["reason"] = j["label"], j["reason"]
    else:
        row["label"], row["reason"] = "unjudged", "no judge configured"
    row["citation_precision"], row["citation_recall"] = citation_scores(ans.citations, q.gold_pages)
    return row


def run(answerer_factory, questions: Sequence[Question], out: Path, judge_llm: LLM | None = None,
        workers: int = 1) -> list[dict]:
    """answerer_factory() -> fresh answerer (toolboxes hold per-run state, so one per worker)."""
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(q: Question) -> dict:
        a = answerer_factory()
        try:
            ans = a.run(q.question)
        except ReplayMiss as e:
            from .agent import Answer

            ans = Answer(answer="", abstained=True, error=f"replay miss: {e}")
        return score_one(q, ans, judge_llm)

    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one, questions))
    else:
        rows = [one(q) for q in questions]
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    return rows


def summarize(rows: Sequence[dict]) -> dict:
    if not rows:
        return {"n": 0}
    lab = np.array([r["label"] for r in rows])
    correct = (lab == "correct").astype(float)
    credit = correct + 0.5 * (lab == "partial")
    answered = lab != "refusal"
    conf = np.array([r.get("confidence", 0) or 0 for r in rows], dtype=float)
    out = {
        "n": len(rows),
        "accuracy": float(correct.mean()),
        "accuracy_ci": list(bootstrap_ci(correct)),
        "accuracy_with_partial": float(credit.mean()),
        "abstention_rate": float(1 - answered.mean()),
        "selective_accuracy": float(correct[answered].mean()) if answered.any() else float("nan"),
        "confidently_wrong_rate": float(((lab == "incorrect") & (conf >= 0.8)).mean()),
        "citation_precision": float(np.mean([r["citation_precision"] for r in rows])),
        "citation_recall": float(np.mean([r["citation_recall"] for r in rows])),
        "ungrounded_citation_rate": float(np.mean([bool(r.get("ungrounded_citations")) for r in rows])),
        "mean_steps": float(np.mean([r.get("steps", 0) for r in rows])),
        "mean_tool_calls": float(np.mean([r.get("n_tool_calls", 0) for r in rows])),
        "tokens_per_question": float(np.mean([r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows])),
        "latency_p50_s": float(np.median([r.get("latency_s", 0) for r in rows])),
        "errors": int(sum(1 for r in rows if r.get("error"))),
    }
    for qt in sorted({r["question_type"] for r in rows}):
        m = np.array([r["question_type"] == qt for r in rows])
        out[f"accuracy[{qt}]"] = float(correct[m].mean())
    num = np.array([r["numeric"] for r in rows])
    if num.any():
        out["accuracy[numeric]"] = float(correct[num].mean())
    return out
