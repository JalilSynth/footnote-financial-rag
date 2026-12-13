"""Two answerers that share one retrieval stack and one output contract.

- SingleShotRAG: retrieve the top pages, one LLM call, JSON answer. The baseline.
- FilingAgent: a tool-using loop (list_filings, search, read_page, calculate, final_answer).
  It can re-query, open the statement page it needs, and do arithmetic with a real calculator.

Both return an Answer with page citations. Citations are checked against the pages the system
actually showed the model; anything else is dropped and reported as ungrounded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from .calculator import calculate
from .data import DocInfo
from .evals import ASKS_NUMBER
from .ingest import Page
from .lexicon import rewrite
from .llm import LLM
from .retrieval import NumericPrior, Retriever, tokenize
from .router import Router
from .tracing import Tracer, get_tracer


class Answer(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)  # "DOC_NAME:page" (0-indexed)
    confidence: float = 0.0
    abstained: bool = False
    ungrounded_citations: list[str] = Field(default_factory=list)
    steps: int = 0
    tool_calls: list[dict] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


REF = re.compile(r"^(.+):(\d+)$")


def best_snippet(text: str, query: str, width: int = 700) -> str:
    """The window of lines with the most query-term overlap."""
    lines = text.split("\n")
    q = set(tokenize(query))
    best, best_s = 0, -1.0
    for i in range(len(lines)):
        chunk, n = [], 0
        for line in lines[i:]:
            chunk.append(line)
            n += len(line) + 1
            if n >= width:
                break
        s = len(q & set(tokenize(" ".join(chunk))))
        if s > best_s:
            best, best_s = i, s
    out, n = [], 0
    for line in lines[best:]:
        out.append(line)
        n += len(line) + 1
        if n >= width:
            break
    return "\n".join(out)


@dataclass
class Toolbox:
    retriever: Retriever
    router: Router
    docs: dict[str, DocInfo]
    pages: dict[tuple[str, int], str]
    numeric_prior: float = 1.0
    seen: set[str] = field(default_factory=set)

    def _search_engine(self, query: str) -> Retriever:
        if self.numeric_prior and ASKS_NUMBER.search(query):
            return NumericPrior(self.retriever, alpha=self.numeric_prior)
        return self.retriever

    def list_filings(self, company: str) -> list[dict]:
        c = company.lower()
        rows = [d for d in self.docs.values() if c in d.company.lower() or c in d.doc_name.lower()]
        return [{"filing": d.doc_name, "type": d.doc_type, "period": d.period} for d in sorted(rows, key=lambda d: d.doc_name)]

    def search(self, query: str, filings: Sequence[str] | None = None, k: int = 5) -> list[dict]:
        filings = [f for f in (filings or []) if f in self.docs] or self.router.route(query).docs or None
        hits = self._search_engine(query).search(rewrite(query), k=k * 3, docs=filings)
        out, seen_pages = [], set()
        for h in hits:
            ref = f"{h.chunk.doc_name}:{h.chunk.page}"
            if ref in seen_pages:
                continue
            seen_pages.add(ref)
            self.seen.add(ref)
            out.append({"ref": ref, "snippet": best_snippet(self.pages[(h.chunk.doc_name, h.chunk.page)], query)})
            if len(out) >= k:
                break
        return out

    def read_page(self, ref: str, max_chars: int = 6000) -> dict:
        m = REF.match(ref.strip())
        if not m or (m.group(1), int(m.group(2))) not in self.pages:
            return {"error": f"unknown page {ref!r}; use refs returned by search"}
        self.seen.add(ref.strip())
        return {"ref": ref.strip(), "text": self.pages[(m.group(1), int(m.group(2)))][:max_chars]}

    def calculate(self, expression: str) -> dict:
        try:
            return {"expression": expression, "result": round(calculate(expression), 6)}
        except Exception as e:  # report, don't crash the loop
            return {"error": str(e)}


TOOLS = [
    {"type": "function", "function": {
        "name": "list_filings", "description": "List the filings available for a company (name, type, fiscal period).",
        "parameters": {"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]}}},
    {"type": "function", "function": {
        "name": "search", "description": "Search filings. Returns page refs (DOC:page) with the most relevant snippet. Restrict to filings when you know them.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "filings": {"type": "array", "items": {"type": "string"}},
            "k": {"type": "integer", "minimum": 1, "maximum": 10}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_page", "description": "Read the full text of one page, by ref from search.",
        "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]}}},
    {"type": "function", "function": {
        "name": "calculate", "description": "Evaluate arithmetic exactly, e.g. '(5363-4869)/4869*100'. Use it for every computation.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "final_answer", "description": "Give the final answer with the page refs it relies on. Set abstain=true if the filings do not contain the answer.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "abstain": {"type": "boolean"}}, "required": ["answer", "citations", "confidence"]}}},
]

AGENT_SYSTEM = """You are a meticulous equity research analyst answering questions about SEC filings.
Rules:
- Find the evidence with the tools. Prefer financial statements (income statement, balance sheet, cash flow statement) for numbers.
- Read the page before you rely on it. Note the units the statement uses (thousands, millions).
- Do every computation with the calculate tool, then state the result in the units the question asks for.
- Cite every page you used as DOC:page refs exactly as the tools returned them.
- If the filings do not contain the answer, call final_answer with abstain=true rather than guess.
- Finish by calling final_answer. Keep the answer short: the number or a 1-3 sentence judgment with the key figures."""


def _finish(ans: Answer, seen: set[str]) -> Answer:
    good = [c for c in ans.citations if c in seen]
    ans.ungrounded_citations = [c for c in ans.citations if c not in seen]
    ans.citations = good
    return ans


class FilingAgent:
    name = "agent"

    def __init__(self, llm: LLM, toolbox: Toolbox, max_steps: int = 10, tracer: Tracer | None = None):
        self.llm, self.tb, self.max_steps = llm, toolbox, max_steps
        self.tracer = tracer or get_tracer()

    def run(self, question: str) -> Answer:
        self.tb.seen = set()
        route = self.tb.router.route(question)
        hint = f"Router suggestion: company={route.company}, likely filings={route.docs}." if route.docs else "Router could not resolve the company."
        messages = [{"role": "system", "content": AGENT_SYSTEM},
                    {"role": "user", "content": f"{question}\n\n({hint})"}]
        ans = Answer(answer="", abstained=True)
        with self.tracer.span("agent.run", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "footnote", "question": question[:300]}) as root:
            for step in range(1, self.max_steps + 1):
                with self.tracer.span("llm.chat", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": self.llm.model,
                                                    "gen_ai.provider.name": self.llm.provider}) as sp:
                    resp = self.llm.chat(messages, tools=TOOLS)
                    sp["attributes"].update({"gen_ai.usage.input_tokens": resp.input_tokens,
                                             "gen_ai.usage.output_tokens": resp.output_tokens, "cached": resp.cached})
                ans.steps, ans.input_tokens, ans.output_tokens = step, ans.input_tokens + resp.input_tokens, ans.output_tokens + resp.output_tokens
                ans.latency_s += resp.latency_s
                if not resp.tool_calls:
                    # Model answered in plain text: accept it, without citations.
                    ans.answer, ans.abstained = (resp.content or "").strip(), not (resp.content or "").strip()
                    break
                messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": [
                    {"id": c["id"] or f"call_{step}_{i}", "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for i, c in enumerate(resp.tool_calls)]})
                final = None
                for i, c in enumerate(resp.tool_calls):
                    name, args = c["name"], c["arguments"]
                    ans.tool_calls.append({"name": name, "arguments": args})
                    with self.tracer.span("tool." + name, **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                                                           "arguments": json.dumps(args)[:500]}):
                        if name == "final_answer":
                            final = args
                            result = {"ok": True}
                        elif name in ("list_filings", "search", "read_page", "calculate"):
                            try:
                                result = getattr(self.tb, name)(**{k: v for k, v in args.items() if not k.startswith("_")})
                            except TypeError as e:
                                result = {"error": f"bad arguments: {e}"}
                        else:
                            result = {"error": f"unknown tool {name}"}
                    messages.append({"role": "tool", "tool_call_id": c["id"] or f"call_{step}_{i}", "content": json.dumps(result)[:8000]})
                if final is not None:
                    ans.answer = str(final.get("answer", "")).strip()
                    ans.citations = [str(x) for x in final.get("citations", [])]
                    ans.confidence = float(final.get("confidence", 0) or 0)
                    ans.abstained = bool(final.get("abstain", False))
                    break
            root["attributes"].update({"steps": ans.steps, "abstained": ans.abstained})
        return _finish(ans, self.tb.seen)


SINGLE_SYSTEM = """You answer questions about SEC filings using only the pages provided.
Do the arithmetic carefully. Mind the units each page uses.
Reply with JSON: {"answer": str, "citations": [refs of pages used, e.g. "3M_2018_10K:59"], "confidence": number 0-1, "abstain": bool}.
Set abstain=true if the pages do not contain the answer."""


class SingleShotRAG:
    name = "single-shot"

    def __init__(self, llm: LLM, toolbox: Toolbox, k: int = 5, max_chars: int = 3500, tracer: Tracer | None = None):
        self.llm, self.tb, self.k, self.max_chars = llm, toolbox, k, max_chars
        self.tracer = tracer or get_tracer()

    def run(self, question: str) -> Answer:
        self.tb.seen = set()
        with self.tracer.span("rag.run", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "footnote-single", "question": question[:300]}):
            with self.tracer.span("retrieve"):
                refs = [h["ref"] for h in self.tb.search(question, k=self.k)]
            context = "\n\n".join(f"[{r}]\n{self.tb.read_page(r, self.max_chars)['text']}" for r in refs)
            messages = [{"role": "system", "content": SINGLE_SYSTEM},
                        {"role": "user", "content": f"Pages:\n{context}\n\nQuestion: {question}"}]
            with self.tracer.span("llm.chat", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": self.llm.model}) as sp:
                resp = self.llm.chat(messages, json_mode=True)
                sp["attributes"].update({"gen_ai.usage.input_tokens": resp.input_tokens, "gen_ai.usage.output_tokens": resp.output_tokens})
        ans = Answer(answer="", steps=1, input_tokens=resp.input_tokens, output_tokens=resp.output_tokens, latency_s=resp.latency_s)
        try:
            data = json.loads(_extract_json(resp.content or "{}"))
            ans.answer = str(data.get("answer", "")).strip()
            ans.citations = [str(x) for x in data.get("citations", [])]
            ans.confidence = float(data.get("confidence", 0) or 0)
            ans.abstained = bool(data.get("abstain", False)) or not ans.answer
        except (json.JSONDecodeError, ValueError) as e:
            ans.answer, ans.error = (resp.content or "").strip(), f"unparseable JSON: {e}"
        return _finish(ans, self.tb.seen)


def _extract_json(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)  # reasoning models (qwen3, deepseek-r1)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    return m.group(0) if m else s


def build_toolbox(pages: Sequence[Page], docs: dict[str, DocInfo], retriever: Retriever) -> Toolbox:
    return Toolbox(retriever=retriever, router=Router(docs), docs=docs, pages={(p.doc_name, p.page): p.text for p in pages})
