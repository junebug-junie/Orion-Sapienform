"""Browser smoke for the live harness card: runs evals/harness_trace_browser.py (real page, mocked socket and API)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

EVAL = Path(__file__).resolve().parents[1] / "evals" / "harness_trace_browser.py"


def test_the_live_harness_card_in_a_real_browser() -> None:
    spec = importlib.util.spec_from_file_location("harness_trace_browser", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.run() == 0
