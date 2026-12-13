"""Regression gate: fail CI when a metric drops below the committed baseline.

evals/gate.json looks like {"retrieval": {"Hybrid + rewrite + numeric prior · routed": {"hit@5": 0.50}}}
with minimum values; answers can be gated the same way on a replayed run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def check(report: dict, thresholds: dict) -> list[str]:
    failures = []
    configs = {c["name"]: c for c in report.get("configs", [])}
    for name, mins in thresholds.get("retrieval", {}).items():
        if name not in configs:
            failures.append(f"missing config in report: {name}")
            continue
        for metric, floor in mins.items():
            v = configs[name].get(metric)
            if v is None or v < floor:
                failures.append(f"{name} {metric} = {v} < {floor}")
    for metric, floor in thresholds.get("answers", {}).items():
        v = report.get("summary", {}).get(metric)
        if v is not None and v < floor:
            failures.append(f"answers {metric} = {v} < {floor}")
    return failures


def main(report_path: str, gate_path: str) -> int:
    report = json.loads(Path(report_path).read_text())
    thresholds = json.loads(Path(gate_path).read_text())
    failures = check(report, thresholds)
    for f in failures:
        print("GATE FAIL:", f)
    if not failures:
        print("gate passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
