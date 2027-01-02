"""Browser smoke for the red with-you pin.

Thin pytest wrapper around evals/with_you_pin_browser.py: the REAL index.html, app.js,
consult.js and with-you.js in Chromium, with Hub APIs mocked. Runs in
.github/workflows/schedule-browser-smoke.yml.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

EVAL = Path(__file__).resolve().parents[1] / "evals" / "with_you_pin_browser.py"


def test_with_you_pin_in_a_real_browser() -> None:
    spec = importlib.util.spec_from_file_location("with_you_pin_browser", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.run() == 0
