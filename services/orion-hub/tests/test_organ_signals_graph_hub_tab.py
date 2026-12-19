"""The Organ Signals tab is retired. Old #signals bookmarks land on Hub."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for candidate in (str(REPO_ROOT), str(HUB_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

INDEX_HTML = HUB_ROOT / "templates" / "index.html"
APP_JS = HUB_ROOT / "static" / "js" / "app.js"
ORG_SIGNALS_JS = HUB_ROOT / "static" / "js" / "organ-signals-graph-ui.js"
API_ROUTES = HUB_ROOT / "scripts" / "api_routes.py"


def test_organ_signals_tab_and_script_are_gone() -> None:
    index_html = INDEX_HTML.read_text(encoding="utf-8")
    app_js = APP_JS.read_text(encoding="utf-8")
    routes = API_ROUTES.read_text(encoding="utf-8")
    assert not ORG_SIGNALS_JS.exists()
    assert 'id="signalsTabButton"' not in index_html
    assert 'id="organ-signals-layer-filter"' not in index_html
    assert "organ-signals-graph-ui.js" not in index_html
    assert ">Organ signals<" not in index_html
    assert "ensureOrganSignalsGraph" not in app_js
    assert "OrionHubOpenOrganSignals" not in app_js
    assert "/api/signals/active" not in app_js
    assert "/api/signals/trace/" not in routes
    assert "/api/signals/active" not in routes
    assert "/api/signals/correlation/" in routes
    assert 'h === "#signals"' in app_js
