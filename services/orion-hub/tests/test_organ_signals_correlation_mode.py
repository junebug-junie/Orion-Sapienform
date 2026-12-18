"""The graph script's signal fetches are gone. The correlation route stays."""

from __future__ import annotations

from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parents[1]
ORG_SIGNALS_JS = HUB_ROOT / "static" / "js" / "organ-signals-graph-ui.js"
API_ROUTES = HUB_ROOT / "scripts" / "api_routes.py"


def test_graph_script_fetches_are_gone_and_correlation_route_remains() -> None:
    assert not ORG_SIGNALS_JS.exists()
    src = API_ROUTES.read_text(encoding="utf-8")
    assert "/api/signals/correlation/{correlation_id}" in src
    assert "correlation_chain_from_cognition_trace" in src
    assert "signals_inspect_cache" not in src
    assert "/api/signals/trace/" not in src
