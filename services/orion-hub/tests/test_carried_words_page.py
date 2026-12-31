"""The page's half of "Bring someone's words": its limits are Hub's, and it works in Firefox and WebKit."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import get_args

import pytest

from orion.schemas import carried

HUB = Path(__file__).resolve().parents[1]
JS = HUB / "static" / "js" / "carried-words.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available: the page's limits were NOT compared")
def test_the_page_and_hub_agree_on_limits_and_choices():
    out = subprocess.run(["node", "-e", f"const c = require({json.dumps(str(JS))}); console.log(JSON.stringify([c.LIMITS, c.PLACES, c.HOW]))"],
                         capture_output=True, text=True, timeout=60, check=True).stdout
    limits, places, how = json.loads(out)
    assert limits == {"parts": carried.MAX_PARTS, "handleChars": carried.MAX_HANDLE_CHARS, "textChars": carried.MAX_TEXT_CHARS}
    assert {p[0] for p in places} == set(get_args(carried.Platform)) and {h[0] for h in how} == set(get_args(carried.Words))
    assert how[0][0] == "not_said" and places[0][0] == "other", "the first choice is the one she did not make"


def test_the_choices_in_code_are_the_choices_in_the_schema():
    assert set(carried._PLATFORMS) == set(get_args(carried.Platform)) and set(carried._HOW) == set(get_args(carried.Words))


def test_in_real_browsers():
    pytest.importorskip("playwright.sync_api")
    spec = importlib.util.spec_from_file_location("carried_words_browser", HUB / "evals" / "carried_words_browser.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.run()
    if code == 2:
        pytest.skip("neither Firefox nor WebKit is installed for playwright: NOT checked in a browser")
    assert code == 0
