"""Footnote demo console.

Runs anywhere Streamlit runs (including Community Cloud) with no API key:
- Retrieval mode needs no LLM at all: router decision, top pages, snippets, gold-page markers.
- Replay mode shows recorded agent runs (runs/*.jsonl) question by question.
- Live mode calls whatever OpenAI-compatible model FOOTNOTE_PROVIDER points at.
On first start it downloads the FinanceBench filings the questions use (~160 MB) and indexes them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("FOOTNOTE_HOME", str(ROOT))

from footnote import config
from footnote.agent import best_snippet, build_toolbox
from footnote.data import download, load_questions
from footnote.lexicon import rewrite
from footnote.tracing import load_traces

st.set_page_config(page_title="Footnote · agentic RAG over SEC filings", page_icon="📑", layout="wide")


@st.cache_resource(show_spinner="Downloading FinanceBench filings and building the index (first run only)…")
def stack():
    from footnote.cli import load_stack
    from footnote.ingest import ingest

    corpus = "all" if config.PAGES_PATH.exists() and not os.environ.get("FOOTNOTE_DEMO_SMALL") else "used"
    if not config.PAGES_PATH.exists():
        download()
        ingest()
    pages, docs, retriever = load_stack(corpus)
    return pages, docs, retriever, corpus


@st.cache_data
def questions():
    return load_questions()


@st.cache_data
def recorded_runs() -> dict[str, dict[str, dict]]:
    out = {}
    for p in sorted(config.RUNS_DIR.glob("*.jsonl")):
        if p.name == "traces.jsonl":
            continue
        out[p.stem] = {r["id"]: r for r in map(json.loads, p.open())}
    return out


pages, docs, retriever, corpus = stack()
tb = build_toolbox(pages, docs, retriever)
qs = questions()
runs = recorded_runs()

st.title("📑 Footnote")
st.caption(f"Evaluation-first agentic RAG over SEC filings · FinanceBench · {len(docs)} filings, {len(pages):,} pages indexed ({corpus} corpus)")

tab_ask, tab_evals, tab_traces = st.tabs(["Ask", "Evals", "Traces"])

with tab_ask:
    left, right = st.columns([3, 2])
    with left:
        source = st.radio("Question", ["From FinanceBench", "Write my own"], horizontal=True)
        q = None
        if source == "From FinanceBench":
            labels = [f"{x.company} · {x.question[:110]}" for x in qs]
            i = st.selectbox("Pick one of the 150 questions", range(len(qs)), format_func=lambda k: labels[k])
            q = qs[i]
            text = q.question
            st.markdown(f"**Gold answer:** {q.answer}")
            st.caption("Gold evidence: " + ", ".join(f"{e.doc_name} p.{e.page + 1}" for e in q.evidence))
        else:
            text = st.text_area("Question", "What is the FY2018 capital expenditure amount (in USD millions) for 3M?")
    with right:
        mode = st.radio("Answer with", ["Retrieval only (no LLM)", "Recorded run (replay)", "Live LLM"],
                        help="Live mode uses FOOTNOTE_PROVIDER / FOOTNOTE_LLM_* environment variables.")

    route = tb.router.route(text)
    st.markdown(f"**Router:** company `{route.company}` · years `{route.years}` · type `{route.doc_type}` → filings `{route.docs}`")
    gold = q.gold_pages if q else set()

    if mode == "Retrieval only (no LLM)":
        hits = tb.search(text, k=5)
        st.markdown(f"**Rewritten query:** `{rewrite(text)[:300]}`")
        for rank, h in enumerate(hits, 1):
            doc, page = h["ref"].rsplit(":", 1)
            is_gold = (doc, int(page)) in gold
            with st.expander(f"{rank}. {doc} · page {int(page) + 1}" + ("  ✅ gold evidence" if is_gold else ""), expanded=rank == 1):
                st.code(h["snippet"], language=None)
    elif mode == "Recorded run (replay)":
        if not runs:
            st.info("No recorded runs yet. Record one with `footnote eval --answerer agent` and a local or free model; the JSONL lands in runs/.")
        elif q is None:
            st.info("Replay works for FinanceBench questions.")
        else:
            name = st.selectbox("Run", list(runs))
            r = runs[name].get(q.id)
            if r is None:
                st.warning("This question is not in that run.")
            else:
                badge = {"correct": "✅", "partial": "🟡", "incorrect": "❌", "refusal": "⏸️"}.get(r["label"], "•")
                st.markdown(f"### {badge} {r['answer'] or '(no answer)'}")
                st.caption(f"{r['label']} · {r['reason']} · confidence {r.get('confidence', 0):.2f} · {r.get('steps', 0)} steps · "
                           f"{r.get('input_tokens', 0) + r.get('output_tokens', 0):,} tokens")
                st.markdown("**Citations:** " + (", ".join(r.get("citations") or []) or "none"))
                if r.get("ungrounded_citations"):
                    st.error("Ungrounded citations dropped: " + ", ".join(r["ungrounded_citations"]))
    else:
        from footnote.agent import FilingAgent
        from footnote.llm import LLM

        llm = LLM(mode="record")
        st.caption(f"Model: {llm.label} at {llm.base_url}")
        if st.button("Run agent", type="primary"):
            with st.spinner("Agent working…"):
                try:
                    ans = FilingAgent(llm, tb).run(text)
                except Exception as e:  # network, auth, model without tool calling
                    st.error(f"{type(e).__name__}: {e}")
                    ans = None
            if ans:
                st.markdown(f"### {ans.answer or '(abstained)'}")
                st.caption(f"confidence {ans.confidence:.2f} · {ans.steps} steps · {ans.input_tokens + ans.output_tokens:,} tokens")
                for c in ans.citations:
                    doc, page = c.rsplit(":", 1)
                    with st.expander(f"{doc} · page {int(page) + 1}" + ("  ✅ gold" if (doc, int(page)) in gold else "")):
                        st.code(best_snippet(tb.pages[(doc, int(page))], text, 1200), language=None)
                with st.expander("Tool calls"):
                    st.json(ans.tool_calls)

with tab_evals:
    md = config.REPORTS_DIR / "retrieval_ablation.md"
    png = config.REPORTS_DIR / "retrieval_ablation.png"
    if png.exists():
        st.image(str(png))
    if md.exists():
        st.markdown(md.read_text())
    for p in sorted(config.REPORTS_DIR.glob("answers_*.json")):
        st.subheader(p.stem.removeprefix("answers_"))
        st.json(json.loads(p.read_text())["summary"], expanded=False)

with tab_traces:
    spans = load_traces(config.RUNS_DIR / "traces.jsonl")
    if not spans:
        st.info("No traces yet. Every agent run appends OpenTelemetry-style spans to runs/traces.jsonl.")
    else:
        roots = [s for s in spans if s["parent_id"] is None][-50:][::-1]
        pick = st.selectbox("Trace", range(len(roots)), format_func=lambda k: f"{roots[k]['attributes'].get('question', '')[:100]} · {roots[k]['duration_ms']:.0f} ms")
        tid = roots[pick]["trace_id"]
        tree = sorted([s for s in spans if s["trace_id"] == tid], key=lambda s: s["start"])
        t0 = tree[0]["start"]
        for s in tree:
            depth = 0 if s["parent_id"] is None else 1
            st.markdown(f"{'&nbsp;' * 6 * depth}`{s['name']}` · +{1000 * (s['start'] - t0):.0f} ms · {s['duration_ms']:.0f} ms · {s['status']}",
                        unsafe_allow_html=True)
