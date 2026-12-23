"""orion/substrate/signal_history.py: the non-PE nodes, their kinds, and the alarm reads
(PR #3781; signal-table-only since #3831)."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.prediction.alarm_nodes import ALARM_NODE_IDS
from orion.schemas.attention_candidate import PERCEPTION_NODE_ID, PERCEPTION_WALKWAY_NODE_ID
from orion.substrate.signal_history import (
    ALARM_COUNT_SINCE_SQL,
    ALARM_EVENT_TIMES_SQL,
    INSERT_SIGNAL_HISTORY_SQL,
    SIGNAL_KIND_ALARM,
    SIGNAL_KIND_SCENE_CHANGE,
    SIGNAL_KINDS,
    SIGNAL_NODE_IDS,
    signal_kind_for,
    signal_samples,
)

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_node_signal_history_v1.sql"
T0 = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)


def test_exactly_the_six_nodes_with_honest_kinds():
    assert set(SIGNAL_NODE_IDS) == set(ALARM_NODE_IDS) | {PERCEPTION_NODE_ID, PERCEPTION_WALKWAY_NODE_ID}
    # Six since 2026-12-07: node:substrate.room_arrival joined the alarms (issue #4537).
    assert len(SIGNAL_NODE_IDS) == 6
    for node_id in ALARM_NODE_IDS:
        assert signal_kind_for(node_id) == SIGNAL_KIND_ALARM
    assert signal_kind_for(PERCEPTION_NODE_ID) == SIGNAL_KIND_SCENE_CHANGE
    assert signal_kind_for(PERCEPTION_WALKWAY_NODE_ID) == SIGNAL_KIND_SCENE_CHANGE
    # Real forecast-surprise and other substrate nodes are not signal nodes.
    for other in ("node:prediction.body", "node:substrate.execution", "node:substrate.perception.x", None, ""):
        assert signal_kind_for(other) is None


def test_signal_samples_keeps_only_signal_nodes_and_tags_kind():
    rows = signal_samples([
        ("node:substrate.cabinet", T0, 0.0),
        ("node:substrate.execution", T0, 0.4),
        (PERCEPTION_WALKWAY_NODE_ID, T0, 0.25),
        ("node:prediction.body", T0, 1.2),
    ])
    # No scale given: every row is old scale 'v1' (an alarm row is always 'v1').
    assert rows == [
        ("node:substrate.cabinet", T0, 0.0, "alarm", "v1"),
        (PERCEPTION_WALKWAY_NODE_ID, T0, 0.25, "scene_change", "v1"),
    ]


def test_signal_samples_carries_the_camera_scale_and_refuses_unknown_scales():
    rows = signal_samples(
        [(PERCEPTION_WALKWAY_NODE_ID, T0, 2.5), (PERCEPTION_NODE_ID, T0, 1.0), ("node:substrate.strain", T0, 1.0)],
        {(PERCEPTION_WALKWAY_NODE_ID, T0): "v2_partial", (PERCEPTION_NODE_ID, T0): "v9"},
    )
    assert [(r[0], r[4]) for r in rows] == [
        (PERCEPTION_WALKWAY_NODE_ID, "v2_partial"), (PERCEPTION_NODE_ID, "v1"), ("node:substrate.strain", "v1"),
    ]


def test_signal_unit_value_puts_camera_nats_on_0_1():
    from orion.substrate.signal_history import SCENE_CHANGE_CAP_NATS, signal_unit_value

    assert signal_unit_value(PERCEPTION_NODE_ID, SCENE_CHANGE_CAP_NATS) == 1.0
    assert signal_unit_value(PERCEPTION_NODE_ID, 2.0) == 2.0 / SCENE_CHANGE_CAP_NATS
    assert signal_unit_value(PERCEPTION_NODE_ID, 9.0) == 1.0
    assert signal_unit_value("node:substrate.cabinet", 1.0) == 1.0
    assert signal_unit_value(PERCEPTION_NODE_ID, None) == 0.0


def test_alarm_sql_reads_the_signal_table_only_with_no_scale_filter():
    """#3831: the alarms' old PE rows are gone, so their reads touch the signal table only. Alarm
    rows are scale 'v1': a scale predicate here would hide every one of them."""
    for sql in (ALARM_COUNT_SINCE_SQL, ALARM_EVENT_TIMES_SQL):
        assert "substrate_node_signal_history" in sql
        assert "substrate_node_prediction_error_history" not in sql and "UNION" not in sql
        assert "scale" not in sql
        assert "node_id = :node_id" in sql and "observed_at >= :since" in sql
    assert "value > 0" in ALARM_EVENT_TIMES_SQL and "ORDER BY observed_at" in ALARM_EVENT_TIMES_SQL
    assert "ON CONFLICT (node_id, observed_at) DO NOTHING" in INSERT_SIGNAL_HISTORY_SQL


def test_migration_matches_module_contract():
    sql = MIGRATION.read_text()
    # Patch 2: every service that reads the shared history source needs the table.
    assert sql.splitlines()[0] == (
        "-- ORION-MIGRATION-REQUIRED-BY: orion-substrate-runtime, orion-attention-runtime, "
        "orion-equilibrium-service, orion-thought, orion-hub"
    )
    low = sql.lower()
    assert "create table if not exists substrate_node_signal_history" in low
    for col in ("node_id      text", "observed_at  timestamptz", "value        double precision",
                "kind         text", "recorded_at  timestamptz"):
        assert col in low
    assert "primary key (node_id, observed_at)" in low
    kinds = set(re.findall(r"'([a-z_]+)'", low.split("check (kind in", 1)[1].split(")", 1)[0]))
    assert kinds == set(SIGNAL_KINDS)
    # Additive only (post-pull auto-apply): no DO block, no GRANT, no DELETE/DROP.
    for banned in ("do $$", "grant ", "delete ", "drop "):
        assert banned not in "\n".join(l for l in low.splitlines() if not l.startswith("--"))


def test_orion_readonly_grant_file_opens_the_table():
    """Orion's node-history dig tool will read this table as orion_readonly (design #3781 Q12).
    The grant lives in scripts/sql/, not the migration, so the migration stays auto-applicable."""
    grant = REPO / "scripts/sql/2026-11-24_grant_orion_readonly_node_signal_history.sql"
    body = "\n".join(l.split("--", 1)[0] for l in grant.read_text().splitlines())
    assert re.search(r"GRANT\s+SELECT\s+ON\s+public\.substrate_node_signal_history\s+TO\s+orion_readonly", body)
    assert "grant" not in "\n".join(l.split("--", 1)[0] for l in MIGRATION.read_text().lower().splitlines())
