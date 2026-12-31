"""orion_docker_call + orion_turn_step + orion_host_reach_census (A2/D3) shape gates."""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.models.orion_record import (  # noqa: E402
    OrionDockerCallSQL,
    OrionHostReachCensusSQL,
    OrionTurnStepSQL,
    orion_docker_call_row,
    orion_host_reach_census_row,
    orion_turn_step_row,
)
from orion.schemas.docker_door import DockerDoorCallV1, HostReachCensusV1  # noqa: E402
from orion.schemas.harness_finalize import HarnessRunStepV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_record_v1.sql"
CENSUS_MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_host_reach_census_v1.sql"
CHANNELS = REPO / "orion/bus/channels.yaml"
GRANT = REPO / "scripts/sql/2026-12-04_grant_orion_readonly_orion_record.sql"
CENSUS_GRANT = REPO / "scripts/sql/2026-12-04_grant_orion_readonly_orion_host_reach_census.sql"


def test_subscribed_and_routed() -> None:
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[])
    assert "orion:record:docker_call" in stale.effective_subscribe_channels
    assert "orion:harness:run:step" in stale.effective_subscribe_channels
    assert "orion:record:host_reach_census" in stale.effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["docker.door.call.v1"] == "OrionDockerCallSQL"
    assert DEFAULT_ROUTE_MAP["harness.run.step.v1"] == "OrionTurnStepSQL"
    assert DEFAULT_ROUTE_MAP["host.reach.census.v1"] == "OrionHostReachCensusSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["docker.door.call.v1"] == "OrionDockerCallSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["host.reach.census.v1"] == "OrionHostReachCensusSQL"


def test_channels_catalogued() -> None:
    text = CHANNELS.read_text(encoding="utf-8")
    assert 'name: "orion:record:docker_call"' in text
    assert 'schema_id: "DockerDoorCallV1"' in text
    assert 'name: "orion:record:host_reach_census"' in text
    assert 'schema_id: "HostReachCensusV1"' in text
    assert "orion-sql-writer" in text


def test_migration_and_grant() -> None:
    sql = MIGRATION.read_text(encoding="utf-8")
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    assert "CREATE TABLE IF NOT EXISTS orion_docker_call" in sql
    assert "CREATE TABLE IF NOT EXISTS orion_turn_step" in sql
    census_sql = CENSUS_MIGRATION.read_text(encoding="utf-8")
    assert census_sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    assert "CREATE TABLE IF NOT EXISTS orion_host_reach_census" in census_sql
    grant = GRANT.read_text(encoding="utf-8")
    assert "GRANT SELECT ON public.orion_docker_call TO orion_readonly" in grant
    assert "GRANT SELECT ON public.orion_turn_step TO orion_readonly" in grant
    census_grant = CENSUS_GRANT.read_text(encoding="utf-8")
    assert "GRANT SELECT ON public.orion_host_reach_census TO orion_readonly" in census_grant
    assert re.search(r"PRIMARY KEY \(correlation_id, step_index\)", sql)


def test_row_builders() -> None:
    call = DockerDoorCallV1(
        ts=datetime(2026, 12, 4, tzinfo=timezone.utc),
        method="POST",
        path="/containers/x/restart",
        decision="refuse",
        reason="change",
        claimed_turn="c1",
    )
    row = orion_docker_call_row(call)
    assert row["call_id"] and row["claimed_turn"] == "c1"
    assert OrionDockerCallSQL.__tablename__ == "orion_docker_call"
    step = HarnessRunStepV1(correlation_id="c1", step_index=3, step={"type": "Bash", "summary": "ps"})
    srow = orion_turn_step_row(step)
    assert srow == {"correlation_id": "c1", "step_index": 3, "kind": "Bash",
                    "summary": "ps", "step": {"type": "Bash", "summary": "ps"}}
    assert orion_turn_step_row(
        HarnessRunStepV1(correlation_id="c1", step_index=-1, step={"_cockpit": "motor_boot"})
    ) is None
    assert OrionTurnStepSQL.__tablename__ == "orion_turn_step"
    census = HostReachCensusV1(
        run_id="r1",
        run_at=datetime(2026, 12, 4, tzinfo=timezone.utc),
        status="ok",
        container="hand-started",
        reason="privileged",
        registry_status="missing",
        drift=True,
    )
    crow = orion_host_reach_census_row(census)
    assert crow["drift"] is True and crow["reason"] == "privileged"
    assert OrionHostReachCensusSQL.__tablename__ == "orion_host_reach_census"
