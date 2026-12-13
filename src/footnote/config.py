"""Paths and settings. Everything can be overridden with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("FOOTNOTE_HOME", Path.cwd()))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdfs"
PAGES_PATH = DATA_DIR / "pages.jsonl"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"

FINANCEBENCH_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_FILE = "financebench_open_source.jsonl"
DOCS_FILE = "financebench_document_information.jsonl"
