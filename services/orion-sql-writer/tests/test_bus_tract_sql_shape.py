"""Thought-path batch: one bus message becomes one row per segment, then 180-day prune."""
from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.schemas.bus_traffic import (  # noqa: E402
    BUS_TRACT_BATCH_KIND,
    BUS_TRACT_CHANNEL,
    BUS_TRACT_RETENTION_DAYS,
    BusTractStepV1,
    BusTractV1,
)

from app.models.bus_tract import BusTractSQL  # noqa: E402
from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402

MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_mind_atlas_tract_v1.sql"
STARTED = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)


def _tract(cid: str = "c1", started: datetime = STARTED) -> dict:
    tract = BusTractV1(
        correlation_id=cid,
        segment_started_at=started,
        ended_at=started + timedelta(seconds=2),
        closed_by="idle",
        steps=[
            BusTractStepV1(organ="hub", channel="orion:a", node="athena", offset_ms=0),
            BusTractStepV1(organ="mind", channel="orion:b", node="athena", offset_ms=2000),
        ],
        step_count=2,
        organ_count=2,
    )
    return tract.model_dump(mode="json")


def _batch(*tracts: dict) -> dict:
    return {
        "schema_version": BUS_TRACT_BATCH_KIND,
        "batch_id": "7d6c1f0e-0000-4000-8000-0000000000bb",
        "node": "athena",
        "tracts": list(tracts),
    }


def test_route_and_subscribe_include_the_tract_channel() -> None:
    assert DEFAULT_ROUTE_MAP[BUS_TRACT_BATCH_KIND] == "BusTractSQL"
    assert BUS_TRACT_CHANNEL in Settings.model_fields["sql_writer_subscribe_channels"].default
    channels = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=["orion:chat:history:log"]).effective_subscribe_channels
    assert BUS_TRACT_CHANNEL in channels


def test_migration_table_matches_the_model() -> None:
    text = MIGRATION.read_text()
    assert text.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    body = re.search(r"CREATE TABLE IF NOT EXISTS bus_tract \((.*?)\);", text, re.S).group(1)
    cols = {ln.split()[0] for ln in body.strip().splitlines() if ln.strip() and not ln.strip().startswith("PRIMARY")}
    assert cols == {c.name for c in BusTractSQL.__table__.columns}
    assert "ix_bus_tract_segment_started_at" in text
    assert BUS_TRACT_RETENTION_DAYS == 180


def test_batch_inserts_one_row_per_segment_skips_duplicates_and_prunes(monkeypatch) -> None:
    import app.tract_persist as persist

    engine = create_engine("sqlite://")
    BusTractSQL.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(persist, "get_session", lambda: Session())
    monkeypatch.setattr(persist, "remove_session", lambda: None)

    old = STARTED - timedelta(days=181)
    sess = Session()
    sess.add(
        BusTractSQL(
            correlation_id="old",
            segment_started_at=old,
            ended_at=old,
            closed_by="idle",
            steps=[],
            step_count=2,
            organ_count=2,
            truncated=False,
        )
    )
    sess.commit()
    sess.close()

    assert persist.write_tract_batch(_batch(_tract("c1"), _tract("c2", STARTED + timedelta(seconds=10)))) == 2
    assert persist.write_tract_batch(_batch(_tract("c1"))) == 0  # same key: first write wins

    sess = Session()
    try:
        rows = sess.query(BusTractSQL).order_by(BusTractSQL.correlation_id).all()
        assert [r.correlation_id for r in rows] == ["c1", "c2"]
        assert rows[0].steps[0]["organ"] == "hub"
        assert rows[0].calls is None
        assert rows[0].enriched_at is None
    finally:
        sess.close()


def test_prune_deletes_the_oldest_row_up_to_the_limit() -> None:
    from app.models.bus_tract import prune_old_tracts

    engine = create_engine("sqlite://")
    BusTractSQL.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    sess = Session()
    for cid, days in (("older", 200), ("old", 190)):
        started = STARTED - timedelta(days=days)
        sess.add(
            BusTractSQL(
                correlation_id=cid,
                segment_started_at=started,
                ended_at=started,
                closed_by="idle",
                steps=[],
                step_count=2,
                organ_count=2,
                truncated=False,
            )
        )
    sess.commit()
    assert prune_old_tracts(sess, now=STARTED, limit=1) == 1
    sess.commit()
    try:
        assert [r.correlation_id for r in sess.query(BusTractSQL).all()] == ["old"]
    finally:
        sess.close()


def test_prune_failure_keeps_the_inserted_rows(monkeypatch) -> None:
    import app.tract_persist as persist

    engine = create_engine("sqlite://")
    BusTractSQL.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(persist, "get_session", lambda: Session())
    monkeypatch.setattr(persist, "remove_session", lambda: None)

    def boom(session, **kwargs):
        raise RuntimeError("prune wedged")

    monkeypatch.setattr(persist, "prune_old_tracts", boom)
    assert persist.write_tract_batch(_batch(_tract("kept"))) == 1
    sess = Session()
    try:
        assert [r.correlation_id for r in sess.query(BusTractSQL).all()] == ["kept"]
    finally:
        sess.close()


@pytest.mark.asyncio
async def test_handler_fans_a_batch_out_and_does_not_use_the_generic_row_path(monkeypatch) -> None:
    import app.worker as worker

    seen: list[dict] = []
    monkeypatch.setattr(worker, "write_tract_batch", lambda payload: seen.append(payload))
    env = BaseEnvelope(
        kind=BUS_TRACT_BATCH_KIND,
        source=ServiceRef(name="orion-bus-mirror"),
        payload=_batch(_tract()),
    )
    await worker._handle_envelope_body(env)
    assert seen == [_batch(_tract())]
    indexes = {idx.name for idx in BusTractSQL.__table__.indexes}
    assert "ix_bus_tract_segment_started_at" in indexes
