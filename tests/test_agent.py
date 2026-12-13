"""Agent loop tests with a scripted fake LLM (no network)."""

import json

from footnote.agent import FilingAgent, SingleShotRAG, build_toolbox
from footnote.answer_eval import score_one, summarize
from footnote.data import Evidence, Question
from footnote.gate import check
from footnote.llm import LLM, ChatResponse, ReplayMiss
from footnote.retrieval import BM25Retriever
from footnote.tracing import Tracer, load_traces


class ScriptedLLM:
    model, provider = "scripted", "test"

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None, json_mode=False):
        self.calls.append(messages)
        step = self.script.pop(0)
        return step(messages) if callable(step) else step


def call(name, **args):
    return ChatResponse(content=None, tool_calls=[{"id": f"c_{name}", "name": name, "arguments": args}],
                        input_tokens=100, output_tokens=20)


def test_agent_searches_reads_computes_and_cites(mini, tmp_path):
    pages, docs, chunks = mini
    tb = build_toolbox(pages, docs, BM25Retriever(chunks))

    def check_search_result(messages):
        res = json.loads(messages[-1]["content"])
        assert res[0]["ref"] == "ACME_2022_10K:2"
        return call("read_page", ref="ACME_2022_10K:2")

    llm = ScriptedLLM([
        call("search", query="Acme 2022 capex", filings=["ACME_2022_10K"]),
        check_search_result,
        call("calculate", expression="300/800*100"),
        call("final_answer", answer="$300 million", citations=["ACME_2022_10K:2", "GLOBEX_2022_10K:0"], confidence=0.9),
    ])
    tracer = Tracer(tmp_path / "t.jsonl")
    ans = FilingAgent(llm, tb, tracer=tracer).run("What was Acme's FY2022 capex in USD millions?")
    assert ans.answer == "$300 million" and not ans.abstained
    assert ans.citations == ["ACME_2022_10K:2"]
    assert ans.ungrounded_citations == ["GLOBEX_2022_10K:0"]  # never shown to the model
    assert ans.steps == 4 and ans.input_tokens == 400
    tool_msgs = [json.loads(m["content"]) for m in llm.calls[-1] if m["role"] == "tool"]
    assert any(isinstance(t, dict) and t.get("result") == 37.5 for t in tool_msgs)
    spans = load_traces(tmp_path / "t.jsonl")
    names = {s["name"] for s in spans}
    assert {"agent.run", "llm.chat", "tool.search", "tool.read_page", "tool.calculate"} <= names
    assert len({s["trace_id"] for s in spans}) == 1

    q = Question(id="x", company="Acme", doc_name="ACME_2022_10K", question="capex?", answer="$300",
                 question_type="metrics-generated", evidence=[Evidence(doc_name="ACME_2022_10K", page=2, text="")])
    row = score_one(q, ans, None)
    assert row["label"] == "correct" and row["citation_precision"] == 1.0
    s = summarize([row])
    assert s["accuracy"] == 1.0 and s["citation_recall"] == 1.0


def test_agent_handles_bad_tool_args_and_step_limit(mini, tmp_path):
    pages, docs, chunks = mini
    tb = build_toolbox(pages, docs, BM25Retriever(chunks))
    llm = ScriptedLLM([call("read_page", wrong="x")] + [call("calculate", expression="1+1")] * 3)
    ans = FilingAgent(llm, tb, max_steps=4, tracer=Tracer(tmp_path / "t.jsonl")).run("q")
    assert ans.abstained and ans.steps == 4


def test_single_shot_json(mini, tmp_path):
    pages, docs, chunks = mini
    tb = build_toolbox(pages, docs, BM25Retriever(chunks))
    llm = ScriptedLLM([ChatResponse(content='<think>hmm</think>{"answer": "$300 million", "citations": ["ACME_2022_10K:2"], "confidence": 0.8}')])
    ans = SingleShotRAG(llm, tb, tracer=Tracer(tmp_path / "t.jsonl")).run("What was Acme's FY2022 capex?")
    assert ans.answer == "$300 million" and ans.citations == ["ACME_2022_10K:2"]


def test_llm_replay_cache(tmp_path):
    cache = tmp_path / "cache.json"
    rec = LLM(provider="ollama", mode="record", cache_path=cache)
    key = rec._key([{"role": "user", "content": "hi"}], None, False)
    cache.write_text(json.dumps({key: {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 3}}}))
    rep = LLM(provider="ollama", mode="replay", cache_path=cache)
    r = rep.chat([{"role": "user", "content": "hi"}])
    assert r.content == "hello" and r.cached and r.input_tokens == 3
    try:
        rep.chat([{"role": "user", "content": "other"}])
        raise AssertionError("expected ReplayMiss")
    except ReplayMiss:
        pass


def test_gate():
    report = {"configs": [{"name": "A", "hit@5": 0.5}]}
    assert check(report, {"retrieval": {"A": {"hit@5": 0.4}}}) == []
    assert check(report, {"retrieval": {"A": {"hit@5": 0.6}}})
    assert check(report, {"retrieval": {"B": {"hit@5": 0.1}}})
