from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_JS_PATH = REPO_ROOT / "services" / "orion-hub" / "static" / "js" / "app.js"
MEMORY_JS_PATH = REPO_ROOT / "services" / "orion-hub" / "static" / "js" / "memory.js"
TEMPLATE_PATH = REPO_ROOT / "services" / "orion-hub" / "templates" / "index.html"


def test_template_includes_memory_graph_bridge_modal_and_a11y() -> None:
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="memoryGraphBridgeModal"' in html
    assert 'id="memoryGraphBridgeSuggest"' in html
    assert 'id="memoryGraphBridgeToMemory"' in html
    assert 'id="memoryGraphBridgeChainHints"' in html
    assert 'id="memoryGraphBridgeModalTitle"' in html
    assert 'id="memoryGraphBridgeMaxTurns"' in html
    assert 'id="memoryGraphBridgeSelectLastKBtn"' in html
    assert 'id="memoryGraphBridgeCyHost"' in html
    assert 'id="memoryGraphDraftCyHost"' in html
    assert "/static/js/memory-graph-draft-ui.js" in html
    assert 'role="dialog"' in html
    assert "aria-modal=\"true\"" in html
    assert "aria-labelledby=\"memoryGraphBridgeModalTitle\"" in html


def _bridge_suggest_block(app_js: str) -> str:
    start = app_js.find("if (suggestBtn) {")
    assert start >= 0
    end = app_js.find("if (toMemBtn)", start)
    assert end > start
    return app_js[start:end]


def test_app_js_wires_memory_graph_bridge_handlers() -> None:
    app_js = APP_JS_PATH.read_text(encoding="utf-8")
    bridge = _bridge_suggest_block(app_js)
    assert "function collectConversationTurnsUpTo" in app_js
    assert "skippedWithoutId" in app_js
    assert "memoryGraphBridgeTurnsCache" in app_js
    assert "verbs: ['memory_graph_suggest']" in bridge
    assert "/api/memory/graph/suggest" in bridge
    assert "/api/chat" not in bridge
    assert "coalesceMemoryGraphSuggestEnvelope" in bridge
    assert "formatSuggestCoalesceUserStatus" in bridge
    assert "coalesceChatSuggestDraft" not in bridge
    assert "Loaded validated role-grounded SuggestDraftV1 JSON." in app_js or "formatSuggestCoalesceUserStatus" in bridge
    assert "No durable memory candidate found" not in app_js
    assert "data.text" not in bridge
    assert re.search(r"draftTa\.value\s*=\s*[^;]*data\.text", bridge) is None
    assert "setupMemoryGraphBridgeModal();" in app_js
    assert "closeMemoryGraphBridgeModal();" in app_js
    assert "CustomEvent('orion-hub-memory-graph-draft-import'" in app_js
    assert "backfillLatestUserTurnIdForGraph" in app_js
    assert "extractCortexStepErrorHint" in app_js
    assert "ensureMemoryGraphBridgeDraftViz" in app_js
    assert "hub-utterance:" in app_js
    assert "rebuildMemoryGraphBridgeTurnList" in app_js
    assert "memoryGraphBridgeAnchorDiv" in app_js
    # The fixed MEMORY_GRAPH_SUGGEST_TIMEOUT_MS constant became a resolver (2026-06-05) so the
    # browser budget follows the server Quick+Brain budget (memory-graph-draft-ui.js).
    assert "function memoryGraphSuggestFetchTimeoutMs()" in app_js
    assert "ui.resolveMemoryGraphSuggestFetchTimeoutMs()" in app_js
    assert "MEMORY_GRAPH_SUGGEST_INPUT_TOTAL_CHARS" in app_js
    assert "MEMORY_GRAPH_SUGGEST_INPUT_PER_TURN_CHARS" in app_js
    assert "Input clipped for reliability" in app_js
    assert "AbortController" in app_js
    assert "Suggest timed out" in app_js


def test_canonical_turn_id_prefers_explicit_meta_over_derived_assistant_suffix() -> None:
    app_js = APP_JS_PATH.read_text(encoding="utf-8")
    start = app_js.find("function canonicalTurnIdForMemoryGraph")
    assert start >= 0
    end = app_js.find("function buildMemoryGraphSuggestUserContent", start)
    assert end > start
    block = app_js[start:end]
    assert "explicitTurn" in block
    assert "explicitMsg" in block
    assert block.index("explicitTurn") < block.index("linkage.targetMessageId")
    assert block.index("explicitMsg") < block.index("linkage.targetMessageId")


def test_template_includes_bridge_diagnostics_panel() -> None:
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="memoryGraphBridgeDiagnostics"' in html
    assert 'id="memoryGraphBridgeCopyDiagnostics"' in html


def _memory_suggest_block(memory_js: str) -> str:
    start = memory_js.find("if (sBtn && draftTa)")
    assert start >= 0
    end = memory_js.find("function refreshVisibleMemorySubview", start)
    assert end > start
    return memory_js[start:end]


def test_memory_js_listens_for_bridge_import_event() -> None:
    memory_js = MEMORY_JS_PATH.read_text(encoding="utf-8")
    suggest = _memory_suggest_block(memory_js)
    assert 'orion-hub-memory-graph-draft-import' in memory_js
    assert "orion_memory_graph_draft_import" in memory_js
    assert "OrionMemoryGraphDraftUI" in memory_js
    assert "/api/memory/graph/suggest" in suggest
    assert "/api/chat" not in suggest
    assert "coalesceMemoryGraphSuggestEnvelope" in suggest
    assert re.search(r"draftTa\.value\s*=\s*[^;]*data\.text", suggest) is None
    assert "parseMemoryGraphDraftJson" in memory_js
    assert "invalid_import_not_suggest_draft_v1" in memory_js
    assert "looksLikeEvidenceEnvelopeOnly" in memory_js
    assert "formatSuggestCoalesceUserStatus" in memory_js
    assert "Loaded validated role-grounded SuggestDraftV1 JSON." in memory_js
    assert "No durable memory candidate found" not in memory_js
    # The fixed MEMORY_GRAPH_SUGGEST_TIMEOUT_MS constant became a resolver (2026-06-05) so the
    # browser budget follows the server Quick+Brain budget (memory-graph-draft-ui.js).
    assert "function memoryGraphSuggestFetchTimeoutMs()" in memory_js
    assert "ui.resolveMemoryGraphSuggestFetchTimeoutMs()" in memory_js
    assert "MEMORY_GRAPH_SUGGEST_INPUT_TOTAL_CHARS" in memory_js
    assert "boundedSuggestPrompt" in memory_js
    assert "Prompt input was clipped" in memory_js
    assert "AbortController" in memory_js
    assert "Suggest timed out" in memory_js
    assert "data.unresolved" in memory_js
    assert "feeling link(s) were not written." in memory_js
