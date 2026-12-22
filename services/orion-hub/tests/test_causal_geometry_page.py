from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import os

import pytest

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

from scripts import api_routes

APP_JS_PATH = HUB_ROOT / "static" / "js" / "app.js"


def test_causal_geometry_route_and_template_and_bundle_are_standalone() -> None:
    template_path = HUB_ROOT / "templates" / "causal_geometry.html"
    js_path = HUB_ROOT / "static" / "js" / "causal-geometry.js"

    template = template_path.read_text(encoding="utf-8")
    script = js_path.read_text(encoding="utf-8")

    assert "Causal Geometry Inspector" in template
    assert 'id="causalGeometryRefreshButton"' in template
    assert 'id="causalGeometrySnapshot"' in template
    assert 'id="causalGeometryHistory"' in template
    assert 'id="causalGeometryProposals"' in template
    assert "/static/js/causal-geometry.js?v={{HUB_UI_ASSET_VERSION}}" in template
    assert "window.OrionHub" not in script
    assert "'/api/causal-geometry/snapshot'" in script
    assert "'/api/causal-geometry/history?limit=20'" in script
    assert "'/api/causal-geometry/proposals?limit=50'" in script
    assert "/adopt" in script
    assert "/reject" in script

    route_paths = {route.path for route in api_routes.router.routes}
    assert "/causal-geometry" in route_paths
    assert "/api/causal-geometry/snapshot" in route_paths
    assert "/api/causal-geometry/history" in route_paths
    assert "/api/causal-geometry/proposals" in route_paths
    assert "/api/causal-geometry/proposals/{proposal_id}/adopt" in route_paths
    assert "/api/causal-geometry/proposals/{proposal_id}/reject" in route_paths


def test_causal_geometry_js_renders_real_tables_not_raw_json_dumps() -> None:
    js_path = HUB_ROOT / "static" / "js" / "causal-geometry.js"
    script = js_path.read_text(encoding="utf-8")

    # Snapshot/history must build real DOM tables, not `target.textContent = JSON.stringify(...)`.
    assert 'createElement(\'table\')' in script
    assert "function renderEdgesTable(" in script
    assert "function renderDivergenceTable(" in script
    assert "'P(real)'" in script or '"P(real)"' in script
    assert "legacy p-value" in script
    assert "score_kind" in script
    assert "function snapshotIsV2(" in script
    assert "BH q" in script
    assert "claim_kind" in script
    assert "function renderHistory(" in script
    assert "Stale snapshot" in script
    assert "Pre-V2" in script

    # Divergence rows must carry a status-derived class for visual highlighting.
    assert "status-both" in script
    assert "status-designed_only" in script
    assert "status-observed_only" in script
    assert "status-insufficient_data" in script


def test_causal_geometry_js_surfaces_trial_status_on_proposal_cards() -> None:
    # orion/substrate/causal_geometry_producer.py appends a "trial_status:<status>"
    # note to every proposal before enqueueing it -- an operator adopting a proposal
    # must be able to see whether real trial evaluation backed it, not just a
    # plausible-looking rationale. This must not be silently dropped in the UI.
    js_path = HUB_ROOT / "static" / "js" / "causal-geometry.js"
    script = js_path.read_text(encoding="utf-8")

    assert "trial_status:" in script
    assert "inconclusive" in script

    # Degraded/empty payloads must be handled explicitly, not fed straight into a table builder.
    assert "No edges in this snapshot." in script
    assert "No divergence entries in this snapshot." in script
    assert "No snapshot history available" in script or "No history available" in script

    # No bare `target.textContent = JSON.stringify(payload` render path left for these sections.
    assert "target.textContent = JSON.stringify(payload, null, 2);" not in script


def test_causal_geometry_js_has_gentle_polling_with_visibility_pause_resume() -> None:
    js_path = HUB_ROOT / "static" / "js" / "causal-geometry.js"
    script = js_path.read_text(encoding="utf-8")

    assert "visibilitychange" in script
    assert "setInterval(" in script
    assert "clearInterval(" in script
    assert 'document.visibilityState === \'hidden\'' in script or 'document.visibilityState === "hidden"' in script


def test_main_hub_has_causal_geometry_navigation_link_in_shell_tabs() -> None:
    index_html = (HUB_ROOT / "templates" / "index.html").read_text(encoding="utf-8")

    assert 'id="causalGeometryTabButton"' in index_html
    assert 'href="#causal-geometry"' in index_html
    assert 'data-hash-target="#causal-geometry"' in index_html
    assert ">Causal Geometry<" in index_html
    causal_geometry_link_block = index_html.split('id="causalGeometryTabButton"', 1)[1].split("</a>", 1)[0]
    assert 'role="button"' in causal_geometry_link_block


def test_main_hub_has_isolated_causal_geometry_shell_panel_embedding_standalone_page() -> None:
    index_html = (HUB_ROOT / "templates" / "index.html").read_text(encoding="utf-8")

    assert '<section id="causal-geometry" data-panel="causal-geometry"' in index_html
    assert 'id="causalGeometryPanelFrame"' in index_html
    assert 'src="/causal-geometry"' in index_html
    assert 'id="causalGeometryPanelStandaloneLink" href="/causal-geometry"' in index_html


def test_causal_geometry_page_keeps_main_shell_untouched() -> None:
    index_html = (HUB_ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    app_js = APP_JS_PATH.read_text(encoding="utf-8")

    assert "causal-geometry.js" not in index_html
    assert "id=\"causalGeometryPanelFrame\"" in index_html
    assert "/api/causal-geometry" not in app_js
    assert "causalGeometryRefreshButton" not in app_js


def test_app_js_includes_causal_geometry_in_shell_tab_switching_without_full_navigation() -> None:
    app_js = APP_JS_PATH.read_text(encoding="utf-8")

    assert 'const causalGeometryTabButton = document.getElementById("causalGeometryTabButton");' in app_js
    assert 'const causalGeometryPanel = document.getElementById("causal-geometry");' in app_js
    assert 'const isCausalGeometry = effectiveTab === "causal-geometry";' in app_js
    assert 'causalGeometryPanel.classList.toggle("hidden", !isCausalGeometry);' in app_js
    assert 'styleTabButton(causalGeometryTabButton, isCausalGeometry);' in app_js
    assert 'causalGeometryTabButton.addEventListener("click", (event) => {' in app_js
    assert 'setActiveTab("causal-geometry");' in app_js
    assert 'history.replaceState(null, "", "#causal-geometry");' in app_js
    assert 'h === "#causal-geometry"' in app_js


def test_app_js_supports_causal_geometry_embed_refresh_without_merging_bundle() -> None:
    app_js = APP_JS_PATH.read_text(encoding="utf-8")

    assert 'const causalGeometryPanelFrame = document.getElementById("causalGeometryPanelFrame");' in app_js
    assert 'const causalGeometryPanelRefresh = document.getElementById("causalGeometryPanelRefresh");' in app_js
    assert 'causalGeometryPanelFrame.contentWindow?.location.reload();' in app_js
    assert "causal-geometry.js" not in app_js


def test_app_js_never_navigates_the_parent_window_for_causal_geometry_tab() -> None:
    """The crux of 'doesn't kill the session': no full-page navigation for this tab.

    The only reload allowed for this feature is on the iframe's own contentWindow, triggered
    by the explicit refresh button -- never window.location/href on the parent Hub page.
    """
    app_js = APP_JS_PATH.read_text(encoding="utf-8")

    lines = app_js.splitlines()
    causal_geometry_lines = [line for line in lines if "causalGeometry" in line or "causal-geometry" in line]
    assert causal_geometry_lines, "expected causal-geometry lines to exist in app.js"

    for line in causal_geometry_lines:
        assert "window.location.href" not in line
        assert "window.location =" not in line

    reload_lines = [line for line in causal_geometry_lines if ".reload()" in line]
    assert len(reload_lines) == 1
    assert "causalGeometryPanelFrame.contentWindow?.location.reload();" in reload_lines[0]


@pytest.mark.asyncio
async def test_api_causal_geometry_snapshot_route_registered_and_degrades_gracefully() -> None:
    payload = await api_routes.api_causal_geometry_snapshot()
    assert "source" in payload
    assert "data" in payload



def test_causal_geometry_page_renders_the_hourly_structure_panel() -> None:
    html = (HUB_ROOT / "templates" / "causal_geometry.html").read_text()
    js = (HUB_ROOT / "static" / "js" / "causal-geometry.js").read_text()
    assert 'id="causalGeometryStructure"' in html
    assert "/api/causal-geometry/structure?limit=48" in js
    assert "function renderStructure" in js
    assert "structure: renderStructure" in js
    assert "provisional" in js  # body-mind coupling is labelled display-only
    # Orion's review of PR #4846: 20 draws shown as draws beaten, not as a probability.
    assert "body draws beaten" in js and "body P(real)" not in js
    assert "function drawsBeaten" in js
    # Orion's round 2: the intro text matches the column, and says the two z values differ in strictness.
    assert "P(real) = share" not in html and "draws beaten" in html
    assert "not comparable" in html
    # Orion's round 3: hours scored on a different channel set are marked.
    assert "function channelSetChanges" in js and "channel set changed" in js


@pytest.mark.parametrize("snapshot_note, says", [
    ("same-trail pairs (both channels carry the same correlation ids) removed: 9 of 90 scored", "are left out of this table"),
    ("message links not read: pairs that carry the same correlation ids were NOT removed", "were NOT left out"),
    ("score is P(real)", "were NOT left out")])   # a snapshot from before the filter
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available in this environment")
def test_structure_panel_names_the_strongest_pairs_of_the_newest_hour_that_has_them(snapshot_note, says) -> None:
    """Issue #4869. Runs the real bundle against a small fake page."""
    from orion.substrate.whole_body_structure_producer import LEFT_OUT_NOTE as LEFT_OUT

    edge = {"source_id": "bus:a", "target_id": "bus:orion:signals:*", "lag_sec": 0, "strength": 0.5, "significance": 0.99,
            "bh_q": 0.01, "link": "same_publisher", "wildcard": True, "claim_kind": "observed_lead", "n_samples": 7}
    snapshot = {"edges": [edge], "notes": [snapshot_note]}
    pairs = [
        {"body": "bus:orion:spark:signal", "mind": "bus:orion:equilibrium:snapshot", "r": 0.82, "link": "same_publisher", "wildcard": False},
        {"body": "body:fan", "mind": "bus:orion:signals:*", "r": 0.51, "link": "none", "wildcard": True},
        {"body": "body:cpu", "mind": "mind:salience_traces", "r": -0.4, "link": "unknown", "wildcard": False},
    ]
    feature = {"observed": 2.6, "null_mean": 2.1, "null_sd": 0.2, "z": 4.4, "p_real": 1.0, "n_null": 20, "channels": 9}
    rows = [
        {"window_end": "H2", "body_mind_coupling": None, "notes": []},
        {"window_end": "H1", "body_mind_coupling": {**feature, "top_pairs": pairs}, "notes": [LEFT_OUT, "a warning"]},
        {"window_end": "H0b", "body_mind_coupling": feature,
         "notes": ["body_mind_coupling leaves out bus:orion:spark:signal and bus:orion:signals:* (same rule, other words)"]},
        {"window_end": "H0", "body_mind_coupling": feature, "notes": ["body_mind_coupling leaves out bus:orion:spark:signal (older rule)"]},
        {"window_end": "H-1", "body_mind_coupling": feature, "notes": []},
    ]
    if snapshot_note.startswith("score is"):  # no rule note anywhere: the draw-noise line must still show
        rows = [{**r, "notes": []} for r in rows]
    harness = """
    const el = () => ({ kids: [], className: '', _t: '', classList: { add() {}, remove() {}, toggle() {} },
      set textContent(v) { this._t = v; this.kids = []; }, get textContent() { return this._t; },
      appendChild(c) { this.kids.push(c); return c; }, addEventListener() {} });
    const els = {};
    global.document = { visibilityState: 'visible', addEventListener() {}, createElement: el,
      getElementById: (id) => (els[id] ??= el()) };
    global.window = { addEventListener() {} };
    global.setInterval = () => 1;
    global.fetch = async (path) => ({ ok: true, json: async () => ({ source: {}, data: path.includes('/structure') ? ROWS : path.includes('/snapshot') ? SNAPSHOT : [] }) });
    SCRIPT
    const flat = (n) => [n._t, ...n.kids.flatMap(flat)].filter(Boolean);
    setTimeout(() => console.log(JSON.stringify([els.causalGeometryStructure, els.causalGeometrySnapshot].map(flat))), 50);
    """
    script = (HUB_ROOT / "static" / "js" / "causal-geometry.js").read_text(encoding="utf-8")
    code = harness.replace("ROWS", json.dumps(rows)).replace("SNAPSHOT", json.dumps(snapshot)).replace("SCRIPT", script)
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    shown, table = json.loads(done.stdout.strip().splitlines()[-1])
    (line,) = [s for s in table if s.startswith("Pairs that carry the same messages")]
    assert says in line and table.index(line) < table.index("source_id")
    head = table.index("source_id")
    cells = dict(zip(table[head:head + 10], table[head + 10:head + 20]))
    assert cells["traffic link"] == "same sender" and cells["pooled channel"] == "yes"
    assert cells["BH q"] == "0.01" and cells["claim_kind"] == "observed_lead" and cells["n_samples"] == "7"
    if snapshot_note.startswith("score is"):
        assert any("not the error of the measurement" in s for s in shown) and not any(s.startswith("counts other") for s in shown)
        return
    # Shown once above the table, not on every row; an older scored row is marked instead.
    assert sum(LEFT_OUT in s for s in shown) == 1 and "a warning" in shown
    marked = [[s for s in shown[shown.index(a):b and shown.index(b)] if s.startswith("counts other channels")]
              for a, b in (("H1", "H0b"), ("H0b", "H0"), ("H0", "H-1"), ("H-1", None))]
    # The rule in force, the rule before it, and no rule at all are told apart (Orion's review of PR #5690).
    assert marked == [[], [], ["counts other channels (left out then: bus:orion:spark:signal)"],
                      ["counts other channels (left out then: none)"]]
    assert "2.60 vs 2.10 ± 0.20" in shown and any("not the error of the measurement" in s for s in shown)
    assert "Strongest body-mind pairs, 24 h ending H1" in shown
    at = shown.index("bus:orion:spark:signal")
    assert shown[at:at + 5] == ["bus:orion:spark:signal", "bus:orion:equilibrium:snapshot", "0.82", "same sender", "—"]
    assert ["bus:orion:signals:*", "0.51", "no traffic link found", "yes"] == shown[at + 6:at + 10]
    assert "not tested" in shown
    assert "H2" in shown and "H0" in shown  # the hourly table still renders under it
