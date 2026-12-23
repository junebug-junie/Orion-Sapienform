"""ATTENTION_WORLD_FIRST_ENABLED=false restores the previous ranking EXACTLY.

Golden outputs were produced from origin/main (dc8eab06c, before world-first)
by tests/fixtures/world_first_parity/scenarios.py. With world-first off, both
contests must reproduce them byte for byte -- including the "always a winner
at 1.0" frame (`all_calm`) that world-first exists to end.

2026-11: the golden's "field" half was regenerated after node:substrate.route
and node:substrate.bus_synaptic were retired (PE suite rebuild step 5): their
baselines left the scenarios, and the field contest's relative salience moved
with them. Regenerated again 2026-11-13 when node:substrate.chat was retired (step 6).
2026-11-24 emptied the field contest of prediction-error nodes: node:substrate.biometrics and
node:substrate.execution, the last two, were retired (#3575, #3576). The field test puts those two
back as members, so it still compares the ranking itself with the unchanged golden; a second test
pins what the real, empty membership gives.
The "broadcast" half is dc8eab06c's, except that the camera node's signal is named scene_change, not
prediction_error (PE retire Patch 3, 2026-11-24): signal_driver, signal_kind and the signal_id made
from them.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from orion.attention.field_attention import selectors

HERE = Path(__file__).resolve().parent / "fixtures" / "world_first_parity"


def _scenarios():
    spec = importlib.util.spec_from_file_location("wf_parity_scenarios", HERE / "scenarios.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _golden() -> dict:
    return json.loads((HERE / "golden.json").read_text())


def test_field_contest_flag_off_matches_pre_world_first_golden(monkeypatch) -> None:
    for node_id in ("node:substrate.biometrics", "node:substrate.execution"):
        monkeypatch.setitem(selectors.PREDICTION_ERROR_NATIVE_TARGETS, node_id, "retired")
    got = json.loads(json.dumps(_scenarios().run_field(), sort_keys=True))
    assert got == _golden()["field"]
    # The old behaviour really is "always a winner at 1.0", even when calm.
    assert got["all_calm"]["dominant_targets"][0]["salience_score"] == 1.0


def test_field_contest_flag_off_has_no_winner_since_the_last_nodes_retired() -> None:
    got = _scenarios().run_field()
    assert {name: frame["dominant_targets"] for name, frame in got.items()} == {"calm_and_spike": [], "all_calm": []}


def test_broadcast_flag_off_matches_pre_world_first_golden(monkeypatch) -> None:
    monkeypatch.setenv("ORION_ATTENTION_TOPDOWN_ENABLED", "false")
    got = json.loads(json.dumps(_scenarios().run_broadcast(), sort_keys=True))
    golden = _golden()["broadcast"]
    for frame in (got["mixed"], golden["mixed"]):
        frame.pop("generated_at", None)
    assert got == golden
    assert "world_first" not in got["mixed"]["debug"]
