"""What sql-writer keeps of a use reading: routed, migrated, granted, and checked against the stored rows (living memory, build 1)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app import living_memory_persist as P  # noqa: E402
from app.settings import Settings  # noqa: E402
from orion.living_memory.tests import world as WORLD  # noqa: E402
from orion.schemas.living_memory import MEMORY_HOLD_CHANNEL, MEMORY_USE_CHANNEL, MemoryHoldV1, MemoryUseReadingV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_living_memory_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql"
DSN = os.getenv("ORION_TEST_PG_URI")
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def reading(**kw):
    base = dict(reading_id="memuse_aaaaaaaaaaaa", correlation_id=WORLD.TURN_A, output_ref="chat_history_log:chat-a",
                list_refs=["recall_telemetry:2"], output_at=NOW, read_at=NOW + timedelta(minutes=11), status="read",
                offered=[WORLD.KILN, WORLD.CANAL], decoys=[WORLD.BAKERY],
                marks=[{"memory_ref": WORLD.KILN, "quote": WORLD.QUOTE}], model_id="m", prompt_version="memory_use.v1")
    return MemoryUseReadingV1(**{**base, **kw})


LISTS = {"2": [WORLD.KILN, WORLD.CANAL]}


def test_subscribed_even_with_a_stale_env_and_both_kinds_are_handled():
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[]).effective_subscribe_channels
    template = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    for channel in (MEMORY_USE_CHANNEL, MEMORY_HOLD_CHANNEL):
        assert channel in stale and channel in template
    assert P.KINDS == {"memory.use_reading.v1", "memory.hold.v1"}


def test_the_migration_auto_applies_and_the_grant_names_every_column():
    from orion import sql_migration_drift as drift

    sql, grant = MIGRATION.read_text(encoding="utf-8"), GRANT.read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(sql, set()) == []
    need = drift.parse_required_by(sql)
    assert need is not None and not need.errors
    for name in set(MemoryUseReadingV1.model_fields) - {"schema_version"} | set(MemoryHoldV1.model_fields) - {"schema_version"}:
        assert name in sql and name in grant


def test_a_reading_that_agrees_with_the_store_passes():
    P.check_reading(reading(), LISTS, WORLD.REPLY)


@pytest.mark.parametrize("kw, lists, reply, why", [
    ({}, LISTS, None, "no stored reply"),
    ({"list_refs": ["recall_telemetry:9"]}, LISTS, WORLD.REPLY, "not this turn's"),
    ({}, {"2": [WORLD.KILN]}, WORLD.REPLY, "did not show"),
    ({}, {"2": [WORLD.KILN, WORLD.CANAL], "3": [WORLD.BAKERY]}, WORLD.REPLY, "decoy that was shown"),
    ({}, LISTS, "A different reply altogether.", "not in the stored reply"),
])
def test_a_reading_that_does_not_is_refused_whole(kw, lists, reply, why):
    with pytest.raises(P.RefusedReading, match=why):
        P.check_reading(reading(**kw), lists, reply)


def test_a_decoy_that_dig_know_printed_as_a_weak_hit_was_shown():
    with pytest.raises(P.RefusedReading, match="decoy that was shown"):
        P.check_reading(reading(), LISTS, WORLD.REPLY, [None, [WORLD.BAKERY]])


@pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
def test_on_real_postgres_a_reply_is_marked_once_and_a_bad_reading_leaves_nothing(monkeypatch):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    from sqlalchemy.orm import Session

    schema = "living_memory_test_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    monkeypatch.setattr(P, "get_session", lambda: Session(engine))
    monkeypatch.setattr(P, "remove_session", lambda: None)

    def one(sql):
        with engine.connect() as c:
            return tuple(c.exec_driver_sql(sql).one())

    try:
        with engine.begin() as c:
            c.exec_driver_sql(WORLD.TABLES)
            c.exec_driver_sql(WORLD.rows())
            for _ in range(2):  # twice: changes nothing
                c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
        with pytest.raises(P.RefusedReading):
            P.write("memory.use_reading.v1", reading(marks=[{"memory_ref": WORLD.KILN, "quote": "words never said"}]).model_dump(mode="json"))
        assert one("SELECT (SELECT count(*) FROM memory_use_reading), (SELECT count(*) FROM memory_mark)") == (0, 0)
        assert P.write("memory.use_reading.v1", reading().model_dump(mode="json")) is True
        assert P.write("memory.use_reading.v1", reading().model_dump(mode="json")) is False  # delivered twice
        again = reading(reading_id="memuse_bbbbbbbbbbbb", marks=[{"memory_ref": WORLD.CANAL, "quote": WORLD.QUOTE}])
        assert P.write("memory.use_reading.v1", again.model_dump(mode="json")) is False  # another reading of the same reply
        assert one("SELECT memory_ref, output_ref, quote FROM memory_mark") == (WORLD.KILN, "chat_history_log:chat-a", WORLD.QUOTE)
        from orion.living_memory import report as R

        with engine.connect() as c:
            got = [dict(r) for r in c.exec_driver_sql(R.ROWS_SQL, {"since": NOW - timedelta(days=1)}).mappings()]
            ages = {r["ref"]: r["at"] for r in c.exec_driver_sql(R.AGES_SQL).mappings()}
        assert got[0]["used"] == [WORLD.KILN] and R.report(got, ages, since=NOW - timedelta(days=1), now=NOW)["used"] == 1
        hold = MemoryHoldV1(event_id="memhold_0123456789ab", memory_ref=WORLD.CANAL, action="hold", because="It was a good day.", at=NOW)
        assert P.write("memory.hold.v1", hold.model_dump(mode="json")) is True
        assert P.write("memory.hold.v1", hold.model_dump(mode="json")) is False
        assert one("SELECT memory_ref, action, because FROM memory_hold_event") == (WORLD.CANAL, "hold", "It was a good day.")
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()
