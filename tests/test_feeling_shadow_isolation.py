"""Lockstep gate for Feeling Patch 1 shadow isolation and Patch 2 retirement (Orion PR #5635 r1 Q7/Q9).

Asserts that all four Patch 1 shadow exclusion / exemption surfaces stay in exact agreement:
1. ``orion.temporal_self.now.SHADOW_NOW_EXCLUDED_KINDS`` (and ``orion-durable-runs`` ``main.py``)
2. ``orion.temporal_self.catchup.EXCLUDED_KINDS`` (Prime catch-up)
3. ``services/orion-explorer/app/readers.py`` ``SKIP_KINDS`` (explorer / Prime agenda)
4. ``config/integration/organs.yaml`` ``organs.feeling.exempt_read``

Patch 2 took ``feeling_transition`` out of all of them. The test compares membership, not the size of a
set, so it still fails when one surface alone hides feeling again (``test_one_surface_alone_is_caught``).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
import yaml

from orion.temporal_self import catchup as temporal_catchup
from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_explorer_skip_kinds() -> frozenset[str]:
    path = REPO_ROOT / "services/orion-explorer/app/readers.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SKIP_KINDS":
                    call = node.value
                    if isinstance(call, ast.Call) and call.args:
                        return frozenset(ast.literal_eval(call.args[0]))
    raise AssertionError("SKIP_KINDS not found in services/orion-explorer/app/readers.py")


def _main_imports_canonical_shadow_excluded_kinds() -> bool:
    path = REPO_ROOT / "services/orion-durable-runs/app/main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "orion.temporal_self.now":
            if any(alias.name == "SHADOW_NOW_EXCLUDED_KINDS" for alias in node.names):
                return True
    return False


@pytest.mark.parametrize("surface", ["now", "catchup", "explorer", "organs"])
def test_one_surface_alone_is_caught(surface, monkeypatch):
    me = sys.modules[__name__]
    hidden = frozenset({"feeling_transition"})
    if surface == "now":
        monkeypatch.setattr(me, "SHADOW_NOW_EXCLUDED_KINDS", hidden)
    elif surface == "catchup":
        monkeypatch.setattr(temporal_catchup, "EXCLUDED_KINDS", temporal_catchup.EXCLUDED_KINDS | hidden)
    elif surface == "explorer":
        monkeypatch.setattr(me, "_extract_explorer_skip_kinds", lambda: hidden)
    else:
        monkeypatch.setattr(yaml, "safe_load", lambda _: {"organs": {"feeling": {"exempt_read": "shadow runtime, a reflex"}}})
    with pytest.raises(AssertionError):
        test_feeling_shadow_exclusion_surfaces_stay_in_lockstep()


def test_feeling_shadow_exclusion_surfaces_stay_in_lockstep():
    assert _main_imports_canonical_shadow_excluded_kinds(), (
        "services/orion-durable-runs/app/main.py must import SHADOW_NOW_EXCLUDED_KINDS from "
        "orion.temporal_self.now (single source of truth)"
    )
    in_shadow = "feeling_transition" in SHADOW_NOW_EXCLUDED_KINDS
    in_catchup = "feeling_transition" in temporal_catchup.EXCLUDED_KINDS
    in_explorer = "feeling_transition" in _extract_explorer_skip_kinds()

    organs_doc = yaml.safe_load((REPO_ROOT / "config/integration/organs.yaml").read_text(encoding="utf-8"))
    feeling_organ = (organs_doc.get("organs") or {}).get("feeling") or {}
    has_exempt_read = bool(feeling_organ.get("exempt_read"))

    assert in_catchup == in_shadow, (
        f"feeling_transition shadow mismatch: SHADOW_NOW_EXCLUDED_KINDS={in_shadow}, "
        f"catchup.EXCLUDED_KINDS={in_catchup}"
    )
    assert in_explorer == in_shadow, (
        f"feeling_transition shadow mismatch: SHADOW_NOW_EXCLUDED_KINDS={in_shadow}, "
        f"explorer SKIP_KINDS={in_explorer}"
    )
    # Feeling stays a reflex after Patch 2: exempt_read remains, with a reason that is no longer "shadow".
    if in_shadow:
        assert has_exempt_read, "Patch 1 shadow keeps feeling.exempt_read"
    else:
        reason = str(feeling_organ.get("exempt_read") or "")
        assert "reflex" in reason.lower() and "shadow" not in reason.lower(), (
            "Patch 2 keeps feeling.exempt_read as a reflex organ; update the reason so it no longer says shadow"
        )


def test_quiet_day_marker_stays_out_of_every_reader_surface():
    """Issue #5646: a forgotten surface must fail here, not wait for a hand-edited count."""
    kind = "feeling_rollup_lane_failed"
    assert kind in SHADOW_NOW_EXCLUDED_KINDS
    assert kind in temporal_catchup.EXCLUDED_KINDS
    assert kind in _extract_explorer_skip_kinds()
    from orion.understanding.evidence import EXCLUDED_KINDS as UNDERSTANDING_EXCLUDED
    assert kind in UNDERSTANDING_EXCLUDED
    organs_doc = yaml.safe_load((REPO_ROOT / "config/integration/organs.yaml").read_text(encoding="utf-8"))
    feeling_sources = ((organs_doc.get("organs") or {}).get("feeling") or {}).get("temporal_sources") or []
    assert kind in feeling_sources
