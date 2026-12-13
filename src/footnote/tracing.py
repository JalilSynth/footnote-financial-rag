"""Tracing with OpenTelemetry GenAI semantic conventions.

Every run produces a tree of spans (question -> llm calls / tool calls) with attributes such as
gen_ai.request.model, gen_ai.usage.input_tokens and gen_ai.tool.name. Spans always go to a
local JSONL file (zero setup, readable in the Streamlit app). If the `otel` extra is installed
and OTEL_EXPORTER_OTLP_ENDPOINT is set, the same spans are also exported over OTLP, so Arize
Phoenix, Langfuse or Jaeger can show them.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path


class Tracer:
    def __init__(self, path: str | Path | None = None, service: str = "footnote"):
        from . import config

        self.path = Path(path or os.environ.get("FOOTNOTE_TRACE_PATH", config.RUNS_DIR / "traces.jsonl"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._otel = None
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                from opentelemetry import trace
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                from opentelemetry.sdk.resources import Resource
                from opentelemetry.sdk.trace import TracerProvider
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                provider = TracerProvider(resource=Resource.create({"service.name": service}))
                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
                trace.set_tracer_provider(provider)
                self._otel = trace.get_tracer(service)
            except ImportError:
                self._otel = None

    def _stack(self) -> list[dict]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    @contextlib.contextmanager
    def span(self, name: str, **attrs):
        stack = self._stack()
        parent = stack[-1] if stack else None
        rec = {
            "trace_id": parent["trace_id"] if parent else uuid.uuid4().hex,
            "span_id": uuid.uuid4().hex[:16],
            "parent_id": parent["span_id"] if parent else None,
            "name": name, "start": time.time(), "attributes": dict(attrs), "status": "ok",
        }
        stack.append(rec)
        otel_cm = self._otel.start_as_current_span(name) if self._otel else contextlib.nullcontext()
        with otel_cm as otel_span:
            try:
                yield rec
            except Exception as e:
                rec["status"] = "error"
                rec["attributes"]["error.type"] = type(e).__name__
                raise
            finally:
                rec["end"] = time.time()
                rec["duration_ms"] = round(1000 * (rec["end"] - rec["start"]), 1)
                stack.pop()
                if otel_span is not None:
                    for k, v in rec["attributes"].items():
                        if isinstance(v, (str, int, float, bool)):
                            otel_span.set_attribute(k, v)
                with self._lock, self.path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")


_default: Tracer | None = None


def get_tracer() -> Tracer:
    global _default
    if _default is None:
        _default = Tracer()
    return _default


def load_traces(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.open()] if p.exists() else []
