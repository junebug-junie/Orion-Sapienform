"""Write path for Orion's Body organ (body economy Patch A3, no Postgres):
``physiology.state.v1`` on ``orion:physiology:state`` -> ``physiology_state``.

Subscribed even under a stale operator channel list (the past silent-no-op incident), routed,
catalogued, the migration matches the model, and the full ``_write`` path (validate -> row ->
insert) lands one row per tick with no_reading readings kept as missing, not 0. Redelivery is a
no-op."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from orion.schemas.physiology import (  # noqa: E402
    PHYSIOLOGY_STATE_CHANNEL,
    PHYSIOLOGY_STATE_KIND,
    PhysiologyConstraintReadingV1,
    PhysiologyStateV1,
)
from orion.schemas.registry import resolve  # noqa: E402

import app.worker as worker  # noqa: E402
from app.models.physiology_state import PhysiologyStateSQL, physiology_state_row  # noqa: E402

T0 = datetime(2026, 10, 23, 18, 0, tzinfo=timezone.utc)
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_physiology_state_v1.sql"
NEEDS_MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_physiology_state_needs_v1.sql"


def _state(**kw) -> PhysiologyStateV1:
    return PhysiologyStateV1(
        tick_id=f"physiology:{T0.isoformat()}", generated_at=T0,
        constraints=[
            PhysiologyConstraintReadingV1(constraint="heat", unit="c", level=29.5, budget=31.0,
                                          budget_kind="soft_line", source_at=T0),
            PhysiologyConstraintReadingV1(constraint="claude", unit="limit_events", level=None,
                                          state="unknown", no_reading="no_observation"),
        ],
        warnings=["lane_capacity:pool_state_unread"], **kw)


def test_subscribed_routed_and_catalogued() -> None:
    from app.settings import DEFAULT_ROUTE_MAP, Settings

    env = dict(line.split("=", 1) for line in (SERVICE_ROOT / ".env_example").read_text().splitlines()
               if line and not line.startswith("#") and "=" in line)
    # A stale operator channel list still receives it (SQL_WRITER_SUBSCRIBE_CHANNELS replaces).
    assert PHYSIOLOGY_STATE_CHANNEL in Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[]).effective_subscribe_channels
    assert PHYSIOLOGY_STATE_CHANNEL in json.loads(env["SQL_WRITER_SUBSCRIBE_CHANNELS"])
    assert DEFAULT_ROUTE_MAP[PHYSIOLOGY_STATE_KIND] == "PhysiologyStateSQL"
    assert json.loads(env["SQL_WRITER_ROUTE_MAP_JSON"])[PHYSIOLOGY_STATE_KIND] == "PhysiologyStateSQL"
    assert worker.MODEL_MAP["PhysiologyStateSQL"] == (PhysiologyStateSQL, PhysiologyStateV1)
    assert PhysiologyStateSQL in worker.INSERT_ONLY_MODELS
    assert resolve("PhysiologyStateV1") is PhysiologyStateV1
    import yaml

    catalog = yaml.safe_load((REPO_ROOT / "orion/bus/channels.yaml").read_text())
    entries = catalog if isinstance(catalog, list) else catalog["channels"]
    ch = next(c for c in entries if c["name"] == PHYSIOLOGY_STATE_CHANNEL)
    assert ch["schema_id"] == "PhysiologyStateV1" and ch["message_kind"] == PHYSIOLOGY_STATE_KIND
    assert ch["producer_services"] == ["orion-durable-runs"] and "orion-sql-writer" in ch["consumer_services"]


def test_migration_columns_match_the_model() -> None:
    text = MIGRATION.read_text()
    block = re.search(r"CREATE TABLE IF NOT EXISTS physiology_state \((.*?)\n\);", text, re.S).group(1)
    migration_cols = {line.split()[0] for line in block.strip().splitlines() if line.strip()}
    needs_text = NEEDS_MIGRATION.read_text()
    migration_cols |= set(re.findall(r"ALTER TABLE physiology_state ADD COLUMN IF NOT EXISTS (\w+)", needs_text))
    model_cols = {c.name for c in inspect(PhysiologyStateSQL).columns}
    assert model_cols == migration_cols
    assert text.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer")
    assert needs_text.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer")


def test_needs_persist_and_an_old_state_writes_null(monkeypatch) -> None:
    """needs-not-cost Patch 1: the need vector lands in its own column; a state without it writes NULL."""
    from orion.schemas.physiology import PhysiologyNeedsV1, PhysiologyNeedV1

    session = _session(monkeypatch)
    st = _state().model_copy(update={"needs": PhysiologyNeedsV1(
        needs=[PhysiologyNeedV1(need="heat", deficit=0.0, raw=29.5),
               PhysiologyNeedV1(need="connection", no_reading="no_history")],
        drive=0.0, unread=1, concern_origins={"promise:curiosity": 3})})
    payload = json.loads(st.model_dump_json())
    assert asyncio.run(worker._write(PhysiologyStateSQL, PhysiologyStateV1, payload, kind=PHYSIOLOGY_STATE_KIND))
    row = session.query(PhysiologyStateSQL).one()
    assert row.needs["drive"] == 0.0 and row.needs["concern_origins"] == {"promise:curiosity": 3}
    assert row.needs["needs"][1]["no_reading"] == "no_history" and row.needs["needs"][1]["deficit"] is None
    assert physiology_state_row(_state())["needs"] is None


def test_row_is_json_safe() -> None:
    row = physiology_state_row(_state())
    json.dumps({k: v for k, v in row.items() if k != "generated_at"})
    assert row["constraints"][0]["source_at"] == "2026-10-23T18:00:00Z"


def _session(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    PhysiologyStateSQL.__table__.create(bind=engine)
    session = sessionmaker(bind=engine)()
    monkeypatch.setattr(worker, "get_session", lambda: session)
    monkeypatch.setattr(worker, "remove_session", lambda: None)
    return session


def test_write_path_persists_one_row_per_tick_and_redelivery_is_a_no_op(monkeypatch) -> None:
    session = _session(monkeypatch)
    payload = _state().model_dump(mode="json")
    assert asyncio.run(worker._write(PhysiologyStateSQL, PhysiologyStateV1, payload, kind=PHYSIOLOGY_STATE_KIND))
    assert not asyncio.run(worker._write(PhysiologyStateSQL, PhysiologyStateV1, payload, kind=PHYSIOLOGY_STATE_KIND))
    rows = session.query(PhysiologyStateSQL).all()
    assert len(rows) == 1
    by = {c["constraint"]: c for c in rows[0].constraints}
    assert by["heat"]["level"] == 29.5
    # A missing reading is stored as missing, never 0.
    assert by["claude"]["level"] is None and by["claude"]["no_reading"] == "no_observation"
    assert rows[0].warnings == ["lane_capacity:pool_state_unread"]


def test_patch_b2_prices_and_strain_are_accepted_and_the_prices_persist(monkeypatch) -> None:
    """Consumer-first (Patch B2): a state carrying the additive ``price`` per reading and the
    ``strain`` dial validates here (extra=forbid models) and the prices land inside the stored
    ``constraints``. ``strain`` has no column; it is recomputable from them (budget.strain_dial)."""
    from orion.physiology.budget import strain_dial

    session = _session(monkeypatch)
    st = _state()
    heat = PhysiologyConstraintReadingV1.model_validate({**st.constraints[0].model_dump(), "price": {
        "value": 0.0, "ceiling": 1.0, "ceiling_source": "provisional", "bind_state": "slack",
        "use": 0.75, "budget": 2.8, "excess": -0.73, "horizon_sec": 21600.0, "why": "room 28.3 C vs line 31.0 C"}})
    claude = PhysiologyConstraintReadingV1.model_validate({**st.constraints[1].model_dump(), "price": {
        "value": 0.0, "ceiling": 1.0, "bind_state": "no_reading", "why": "state unknown"}})
    priced = st.model_copy(update={"constraints": [heat, claude]})
    priced = priced.model_copy(update={"strain": strain_dial(priced.constraints)})
    payload = json.loads(priced.model_dump_json())
    assert asyncio.run(worker._write(PhysiologyStateSQL, PhysiologyStateV1, payload, kind=PHYSIOLOGY_STATE_KIND))
    row = session.query(PhysiologyStateSQL).one()
    by = {c["constraint"]: c for c in row.constraints}
    assert by["heat"]["price"]["bind_state"] == "slack" and by["heat"]["price"]["use"] == 0.75
    assert by["claude"]["price"]["bind_state"] == "no_reading"
    again = [PhysiologyConstraintReadingV1.model_validate(c) for c in row.constraints]
    assert strain_dial(again) == priced.strain


def test_energy_rebase_warning_round_trips_from_price_state_to_the_row(monkeypatch) -> None:
    """Orion's review of PR #4944: the boundary that failed live (issue #4892) is the bus payload ->
    sql-writer parse -> row, not the carry. Real price_state on two ticks (the re-base tick and the next),
    each state serialised as on the bus, parsed as sql-writer parses it, written: both rows carry the
    same energy_price_rebased:<from>-><to>@<time> string, one copy per row."""
    from datetime import timedelta

    from orion.physiology.body import BodyInputs, EnergyHour, EnergyInput, EnergyPrice, HeatInput, HostWattsInput, \
        JuniperInput, LaneInput
    from orion.physiology.budget import BudgetConfig, price_state
    from orion.schemas.physiology import parse_physiology_state

    session = _session(monkeypatch)
    start = datetime(2026, 10, 1, 6, 0, tzinfo=timezone.utc)
    energy = EnergyInput(True, month_start=start, hours=[EnergyHour(start + timedelta(hours=i), 2.0)
                                                        for i in range(26 * 24)],
                         prices=[EnergyPrice(start, 0.1213)])
    body = BodyInputs(heat=HeatInput(False), energy=energy, lanes=LaneInput(False), juniper=JuniperInput(False),
                      host_watts=HostWattsInput(False, {}))
    cfg = BudgetConfig(heat_config=None, heat_config_error="unset", energy_activity_allowance_usd=30.0)
    reading = PhysiologyConstraintReadingV1(constraint="energy", unit="usd", level=round(26 * 24 * 2.0 * 0.1213, 4),
                                            budget=100.0, budget_kind="envelope")
    carry = {"energy": {"price": 1.0, "bind": True, "at": (T0 - timedelta(minutes=2)).isoformat()}}
    expected = f"energy_price_rebased:envelope->activity@{T0.isoformat()}"
    for now in (T0, T0 + timedelta(minutes=2)):
        st = PhysiologyStateV1(tick_id=f"physiology:{now.isoformat()}", generated_at=now, constraints=[reading])
        priced, carry = price_state(st, body, carry, now, cfg)
        on_bus = json.loads(priced.model_dump_json())
        assert expected in parse_physiology_state(on_bus).warnings
        assert asyncio.run(worker._write(PhysiologyStateSQL, PhysiologyStateV1, on_bus, kind=PHYSIOLOGY_STATE_KIND))
    rows = session.query(PhysiologyStateSQL).order_by(PhysiologyStateSQL.generated_at).all()
    assert len(rows) == 2
    for row in rows:
        assert row.warnings.count(expected) == 1
