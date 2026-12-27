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
from orion.living_memory.sql import CURRENT_MARK  # noqa: E402
from orion.living_memory.tests import world as WORLD  # noqa: E402
from orion.schemas.living_memory import (  # noqa: E402
    MEMORY_HOLD_CHANNEL, MEMORY_MARK_VOID_CHANNEL, MEMORY_USE_CHANNEL, MemoryHoldV1, MemoryMarkVoidV1, MemoryUseReadingV1,
)

MIGRATION = REPO / "services/orion-sql-db/manual_migration_living_memory_v1.sql"
INDEX = REPO / "services/orion-sql-db/manual_migration_recall_telemetry_corr_id_idx_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql"
VOID_MIGRATION = REPO / "services/orion-sql-db/manual_migration_memory_mark_void_v1.sql"
VOID_GRANT = REPO / "scripts/sql/2026-12-27_grant_orion_readonly_memory_mark_void.sql"
DSN = os.getenv("ORION_TEST_PG_URI")
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def reading(**kw):
    base = dict(reading_id="memuse_aaaaaaaaaaaa", correlation_id=WORLD.TURN_A, output_ref="chat_history_log:chat-a",
                list_refs=["recall_telemetry:2"], output_at=NOW, read_at=NOW + timedelta(minutes=11), status="read",
                offered=[WORLD.KILN, WORLD.CANAL], decoys=[WORLD.BAKERY],
                marks=[{"memory_ref": WORLD.KILN, "quote": WORLD.QUOTE}], model_id="m", prompt_version="memory_use.v1")
    return MemoryUseReadingV1(**{**base, **kw})


LISTS = {"2": [WORLD.KILN, WORLD.CANAL]}


def test_subscribed_even_with_a_stale_env_and_every_kind_is_handled():
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[]).effective_subscribe_channels
    template = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    for channel in (MEMORY_USE_CHANNEL, MEMORY_HOLD_CHANNEL, MEMORY_MARK_VOID_CHANNEL):
        assert channel in stale and channel in template
    assert P.KINDS == {"memory.use_reading.v1", "memory.hold.v1", "memory.mark_void.v1"} == set(P.WRITERS)


def test_the_migration_auto_applies_and_the_grant_names_every_column():
    from orion import sql_migration_drift as drift

    sql, grant = MIGRATION.read_text(encoding="utf-8"), GRANT.read_text(encoding="utf-8")
    # What is live already: an index on one of these must be CONCURRENTLY, or the pull refuses the file.
    for text in (sql, INDEX.read_text(encoding="utf-8")):
        assert drift.auto_apply_refusals(text, {"recall_telemetry", "chat_history_log", "episode_memory"}) == []
    need = drift.parse_required_by(sql)
    assert need is not None and not need.errors
    for name in set(MemoryUseReadingV1.model_fields) - {"schema_version"} | set(MemoryHoldV1.model_fields) - {"schema_version"}:
        assert name in sql and name in grant
    void = VOID_MIGRATION.read_text(encoding="utf-8")
    assert drift.auto_apply_refusals(void, {"memory_mark", "memory_use_reading"}) == []
    assert not drift.parse_required_by(void).errors
    for name in set(MemoryMarkVoidV1.model_fields) - {"schema_version"}:
        assert name in void and name in VOID_GRANT.read_text(encoding="utf-8")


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
            c.exec_driver_sql("CREATE TABLE orion_turn_step (correlation_id text, step_index int, recorded_at timestamptz, step jsonb)")
            for _ in range(2):  # twice: changes nothing
                c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
                c.exec_driver_sql(VOID_MIGRATION.read_text(encoding="utf-8"))
        with pytest.raises(P.RefusedReading):
            P.write("memory.use_reading.v1", reading(marks=[{"memory_ref": WORLD.KILN, "quote": "words never said"}]).model_dump(mode="json"))
        assert one("SELECT (SELECT count(*) FROM memory_use_reading), (SELECT count(*) FROM memory_mark)") == (0, 0)
        assert P.write("memory.use_reading.v1", reading().model_dump(mode="json")) is True
        assert P.write("memory.use_reading.v1", reading().model_dump(mode="json")) is False  # delivered twice
        again = reading(reading_id="memuse_bbbbbbbbbbbb", marks=[{"memory_ref": WORLD.CANAL, "quote": WORLD.QUOTE}])
        assert P.write("memory.use_reading.v1", again.model_dump(mode="json")) is False  # another reading of the same reply
        assert one("SELECT memory_ref, output_ref, quote FROM memory_mark") == (WORLD.KILN, "chat_history_log:chat-a", WORLD.QUOTE)
        # A repaired reader reads it again. Both readings stay, and only the newer one's marks count.
        fixed = reading(reading_id="memuse_cccccccccccc", prompt_version="memory_use.v2", read_at=NOW + timedelta(days=15),
                        marks=[{"memory_ref": WORLD.CANAL, "quote": WORLD.QUOTE}])
        current = f"SELECT string_agg(m.memory_ref, ',') FROM memory_mark m WHERE {CURRENT_MARK}"
        failed = fixed.model_copy(update={"reading_id": "memuse_dddddddddddd", "prompt_version": "memory_use.v3", "status": "unreadable",
                                          "marks": [], "read_at": NOW + timedelta(days=16)})
        assert P.write("memory.use_reading.v1", failed.model_dump(mode="json")) is True and one(current) == (WORLD.KILN,)
        assert P.write("memory.use_reading.v1", fixed.model_dump(mode="json")) is True and one(current) == (WORLD.CANAL,)
        from orion.living_memory import hand_read as H, report as R

        with engine.connect() as c:
            got = [dict(r) for r in c.exec_driver_sql(R.ROWS_SQL, {"since": NOW - timedelta(days=1), "version": "memory_use.v1"}).mappings()]
            offered = c.exec_driver_sql(R.TURNS_OFFERED_SQL, {"since": datetime(2020, 1, 1, tzinfo=timezone.utc),
                                                              "until": datetime(2100, 1, 1, tzinfo=timezone.utc)}).mappings().all()
            by_hand = c.exec_driver_sql(H.PICK_SQL, {"since": NOW - timedelta(days=1), "version": "memory_use.v1", "n": 20}).mappings().all()
            ages = {r["ref"]: r["at"] for r in c.exec_driver_sql(R.AGES_SQL).mappings()}
        assert [t["output_ref"] for t in offered] == ["chat_history_log:chat-a"]  # not the test run, not the other source
        assert [r["used"] for r in by_hand] == [[WORLD.KILN]]
        assert got[0]["used"] == [WORLD.KILN] and R.report(got, ages, since=NOW - timedelta(days=1), now=NOW)["used"] == 1
        hold = MemoryHoldV1(event_id="memhold_0123456789ab", memory_ref=WORLD.CANAL, action="hold", because="It was a good day.", at=NOW)
        assert P.write("memory.hold.v1", hold.model_dump(mode="json")) is True
        assert P.write("memory.hold.v1", hold.model_dump(mode="json")) is False
        assert one("SELECT memory_ref, action, because FROM memory_hold_event") == (WORLD.CANAL, "hold", "It was a good day.")

        def void(n, action="void", ref=WORLD.CANAL):
            return P.write("memory.mark_void.v1", MemoryMarkVoidV1(
                event_id=f"memvoid_{n:012x}", output_ref="chat_history_log:chat-a", memory_ref=ref, action=action, because="I did not.",
                at=NOW + timedelta(days=20, minutes=n)).model_dump(mode="json"))

        with pytest.raises(P.RefusedVoid, match="no mark of"):
            void(1, ref=WORLD.BAKERY)
        assert void(2) is True and void(2) is False and one(current) == (None,)
        # A still newer reader makes the same false mark again: it stays out.
        newest = fixed.model_copy(update={"reading_id": "memuse_eeeeeeeeeeee", "prompt_version": "memory_use.v4", "read_at": NOW + timedelta(days=30)})
        assert P.write("memory.use_reading.v1", newest.model_dump(mode="json")) is True and one(current) == (None,)
        from orion.dig import holding as D

        with engine.connect() as c:
            [mark] = c.exec_driver_sql(D.ALL_MARKS_SQL).scalars().all()
            assert (mark["memory_ref"], mark["last"], mark["because"]) == (WORLD.CANAL, "void", "I did not.")
            assert c.exec_driver_sql(D.MARKS_SQL).all() == []
            [v4] = c.exec_driver_sql(R.ROWS_SQL, {"since": NOW - timedelta(days=1), "version": "memory_use.v4"}).mappings()
            assert (v4["used"], v4["named"]) == ([], 1)
            [gone] = c.exec_driver_sql(R.VOIDED_SQL).mappings()
            assert gone["ref"] == WORLD.CANAL and gone["said_before_newest_reading"] is True and gone["counted_from"] is not None and gone["known_turn"] is False and mark["known_turn"] is False
            assert c.exec_driver_sql(R.LOOKED_SQL, {"since": NOW}).scalar() == 0
        assert void(3, "restore") is True and one(current) == (WORLD.CANAL,)
        assert one("SELECT count(*) FROM memory_mark") == (3,)  # nothing was deleted
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()
