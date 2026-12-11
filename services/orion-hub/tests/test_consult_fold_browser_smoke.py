"""Browser smoke for folding a consult in Hub chat (PR #4917).

Thin pytest wrapper around evals/consult_fold_browser.py: the REAL index.html, app.js and consult.js
in Chromium, with /api/consults?recent_hours=48 and the chat websocket mocked (no Hub process).
Covers the changed interaction: the open line pins, a click in the text folds after the wait, a
double-click keeps a word selected, and a slow double-click's late second click is dropped and
teaches the wait. Runs on every pull request in .github/workflows/schedule-browser-smoke.yml.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

EVAL = Path(__file__).resolve().parents[1] / "evals" / "consult_fold_browser.py"


def test_consult_fold_in_a_real_browser() -> None:
    spec = importlib.util.spec_from_file_location("consult_fold_browser", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.run() == 0
