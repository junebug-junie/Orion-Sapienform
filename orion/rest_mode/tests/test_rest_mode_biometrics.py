"""A resting host through the biometrics loop: old pressure is cleared, no new concern is raised."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.biometrics.node_catalog import NodeCatalog
from orion.schemas.biometrics_projection import (
    ActiveNodePressureProjectionV1,
    ActiveNodePressureStateV1,
    NodeBiometricsProjectionV1,
    NodeBiometricsStateV1,
)
from orion.substrate.biometrics_loop.pressure_organ import (
    build_absence_trigger_event,
    invoke_biometrics_pressure,
    sweep_absent_nodes,
    sweep_suppressible_nodes,
)

NOW = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)
CATALOG = NodeCatalog.load(Path(__file__).resolve().parents[3] / "config" / "biometrics" / "node_catalog.yaml")


def _roles(catalog):
    bio = NodeBiometricsProjectionV1(projection_id="b", generated_at=NOW, nodes={
        "circe": NodeBiometricsStateV1(node_id="circe", last_seen_at=NOW - timedelta(hours=1), expected_online=True,
                                       capabilities=["llm_inference"])})
    pressure = ActiveNodePressureProjectionV1(projection_id="p", generated_at=NOW, nodes={
        "circe": ActiveNodePressureStateV1(node_id="circe", active_pressures=["availability"], pressure_score=1.0,
                                           availability_status="stale", last_updated_at=NOW)})
    swept = sweep_absent_nodes(node_bio=bio, catalog=catalog, now=NOW), sweep_suppressible_nodes(
        node_bio=bio, active_pressure=pressure, catalog=catalog, now=NOW)
    out = invoke_biometrics_pressure(trigger_event=build_absence_trigger_event("circe", now=NOW), node_bio=bio,
                                     active_pressure=pressure, catalog=catalog, now=NOW)
    return swept, {e.atom.semantic_role for e in out.candidate_events if e.atom}


@pytest.mark.parametrize("resting,swept,wanted,unwanted", [
    ({"circe"}, ([], ["circe"]), "node_pressure_suppressed", "node_availability_concern"),
    (set(), (["circe"], []), "node_availability_concern", "node_pressure_suppressed"),
])
def test_silence(resting, swept, wanted, unwanted):
    got, roles = _roles(CATALOG.with_resting(resting))
    assert got == swept
    assert wanted in roles and unwanted not in roles


def test_the_overlay_changes_only_the_resting_host_and_not_the_catalog():
    live = CATALOG.with_resting({"circe"})
    assert live.resolve("circe.tail348bbe.ts.net").expected_online is False
    assert live.resolve("athena").expected_online and live.resolve("circe").capabilities
    assert CATALOG.resolve("circe").expected_online
    assert CATALOG.with_resting(set()) is CATALOG
