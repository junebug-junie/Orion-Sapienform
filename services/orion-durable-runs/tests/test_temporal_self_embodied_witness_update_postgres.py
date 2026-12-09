"""Issue #4788 on real Postgres: a late camera witness updates an already-stored embodied_action event.

INSERT_EVENT_SQL keeps the first row for every kind, except embodied_action when the witness fields changed: then
label, verdict and payload take the new values and ingested_at moves, so GET /temporal-self/now (which reads by
ingested_at) shows the drive again with the witness words. Both orders, and an unchanged refold, are covered.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS), str(SERVICE_ROOT / "evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

T = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)
TZ = "America/Denver"


def _row(status="failed", **kw):
    row = {"action_id": "a-1", "body_id": "hermes-car", "node": "hermes", "source": "attended_operator",
           "who": "hermes", "correlation_id": "c1", "requested": {"left": 40, "right": 40, "ttl_ms": 200},
           "applied": {}, "status": status, "reason": "no_ack_from_uno", "motion_observed": None,
           "witness_reason": None, "started_at": T, "ended_at": T + timedelta(milliseconds=300),
           "stored_at": T + timedelta(seconds=2)}
    row.update(kw)
    return row


def with_db(fn):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import temporal_self_fixture_db as fdb

    async def go():
        schema = "ts_witness_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await fdb.create_schema(conn)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def _store(pool, ev, *, late=False, salience=None):
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row

    async with pool.connection() as conn:
        await conn.execute(INSERT_EVENT_SQL, event_row(ev, late=late, salience=salience))


async def _get(pool, event_id):
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT label, verdict, payload_json, ingested_at, late_unfolded, occurred_at, salience"
            " FROM temporal_self_event"
            " WHERE event_id = %s", (event_id,))).fetchone()


async def _age_ingested(pool, event_id):
    """Push ingested_at an hour back, as if the now already showed the row."""
    async with pool.connection() as conn:
        await conn.execute("UPDATE temporal_self_event SET ingested_at = ingested_at - interval '1 hour'"
                           " WHERE event_id = %s", (event_id,))


def test_failed_drive_stored_first_then_witnessed_shows_the_witness_words():
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row())
        await _store(pool, first, salience=0.2)
        before = await _get(pool, first.event_id)
        assert "motion not observed" in before["label"]
        await _age_ingested(pool, first.event_id)
        aged = (await _get(pool, first.event_id))["ingested_at"]
        witnessed = S.embodied_action(_row(motion_observed=False, witness_reason="witnessed",
                                           stored_at=T + timedelta(minutes=5)))
        assert witnessed.event_id == first.event_id
        await _store(pool, witnessed)  # as the chronicle sends it: a stored id is never re-scored, salience None
        after = await _get(pool, first.event_id)
        assert after["salience"] == 0.2  # a revision keeps its first-store rank (PR #4797 review 2; issue #4841)
        assert "witness saw no motion" in after["label"]
        assert after["payload_json"]["witness_reason"] == "witnessed"
        assert after["payload_json"]["motion_observed"] is False
        assert after["verdict"] == "failed"
        assert after["ingested_at"] > aged  # the now reads it as new again
        assert after["occurred_at"] == before["occurred_at"]  # when it happened does not move

    with_db(scenario)


def test_witnessed_first_then_an_unchanged_refold_keeps_the_row_and_its_ingest_time():
    from orion.temporal_self import sources as S

    async def scenario(pool):
        ev = S.embodied_action(_row(motion_observed=True, witness_reason="witnessed", status="completed",
                                    reason="applied_output_ttl_elapsed"))
        await _store(pool, ev)
        await _age_ingested(pool, ev.event_id)
        before = await _get(pool, ev.event_id)
        assert before["label"].startswith("drove ")
        await _store(pool, ev)  # a refold after a reset: same witness fields
        after = await _get(pool, ev.event_id)
        assert after["ingested_at"] == before["ingested_at"] and after["label"] == before["label"]

    with_db(scenario)


def test_a_late_witness_store_keeps_the_late_flag_rule():
    """The witness update arriving as a late row still updates the words; late_unfolded follows the old rule."""
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row(status="timeout"))
        await _store(pool, first)
        await _store(pool, S.embodied_action(_row(status="timeout", motion_observed=True,
                                                  witness_reason="witnessed")), late=True)
        after = await _get(pool, first.event_id)
        assert "motion witnessed" in after["label"] and after["late_unfolded"] is False

    with_db(scenario)


def test_late_then_late_witness_keeps_the_row_unfolded_and_updates_the_words():
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row(status="timeout"))
        await _store(pool, first, late=True)
        await _store(pool, S.embodied_action(_row(status="timeout", motion_observed=False,
                                                  witness_reason="witnessed")), late=True)
        after = await _get(pool, first.event_id)
        assert "witness saw no motion" in after["label"] and after["late_unfolded"] is True

    with_db(scenario)


def test_other_kinds_still_keep_the_first_row():
    from orion.schemas.temporal_self import TemporalSelfEventV1

    async def scenario(pool):
        def ev(label, witness):
            return TemporalSelfEventV1(event_id="embodied_body_event:pbs-1", day_id="2026-12-08", occurred_at=T,
                                       source_kind="embodied_body_event", source_table="embodied_body_event",
                                       source_ref="pbs-1", label=label, verdict="link_lost",
                                       payload={"witness_reason": witness})
        await _store(pool, ev("first", None))
        await _store(pool, ev("second", "witnessed"))
        assert (await _get(pool, "embodied_body_event:pbs-1"))["label"] == "first"

    with_db(scenario)


def _tl(*statuses):
    return [{"status": s, "reason": None, "observed_at": f"2026-12-08T18:00:0{i}+00:00", "event_id": f"e{i}"}
            for i, s in enumerate(statuses)]


def test_a_late_ack_turning_timeout_into_completed_updates_the_stored_words():
    """PR #4797 review, question 2: sql-writer's merge_action_row moves status timeout -> completed when a late ack
    lands, with no witness change. The stored label and verdict must follow, not keep "timeout" forever."""
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row(status="timeout", timeline=_tl("accepted", "timeout")))
        await _store(pool, first)
        await _age_ingested(pool, first.event_id)
        aged = await _get(pool, first.event_id)
        late = S.embodied_action(_row(status="completed", reason="applied_output_ttl_elapsed",
                                      timeline=_tl("accepted", "timeout", "completed"),
                                      stored_at=T + timedelta(minutes=1)))
        assert late is not None and late.event_id == first.event_id
        await _store(pool, late)
        after = await _get(pool, first.event_id)
        assert after["verdict"] == "completed" and "applied after timeout" in after["label"]
        assert after["ingested_at"] > aged["ingested_at"]
        (old,) = after["payload_json"]["supersedes"]
        assert old["verdict"] == "timeout" and old["label"] == aged["label"]

    with_db(scenario)


def test_each_revision_keeps_the_words_it_replaced_and_the_now_marks_it():
    """PR #4797 review, question 3: the words Orion was shown first stay recoverable after each rewrite, and the now
    shows the rewritten row as a revision of the same drive."""
    from orion.temporal_self import sources as S
    from orion.temporal_self.now import now_label

    async def scenario(pool):
        first = S.embodied_action(_row())
        await _store(pool, first)
        shown = await _get(pool, first.event_id)
        await _store(pool, S.embodied_action(_row(motion_observed=False, witness_reason="witnessed")))
        second = await _get(pool, first.event_id)
        await _store(pool, S.embodied_action(_row(status="stopped_by_safety", motion_observed=False,
                                                  witness_reason="witnessed",
                                                  timeline=_tl("failed", "stopped_by_safety"))))
        third = await _get(pool, first.event_id)
        sup = third["payload_json"]["supersedes"]
        assert [s["label"] for s in sup] == [shown["label"], second["label"]]
        assert sup[0]["witness_reason"] is None and sup[1]["motion_observed"] is False
        assert third["verdict"] == "stopped_by_safety"
        assert now_label("embodied_action", third["label"], third["verdict"],
                         third["payload_json"]).startswith("revised: ")
        assert not now_label("embodied_action", shown["label"], shown["verdict"],
                             shown["payload_json"]).startswith("revised: ")
        # A refold of the current row adds nothing.
        await _store(pool, S.embodied_action(_row(status="stopped_by_safety", motion_observed=False,
                                                  witness_reason="witnessed",
                                                  timeline=_tl("failed", "stopped_by_safety"))))
        assert len((await _get(pool, first.event_id))["payload_json"]["supersedes"]) == 2

    with_db(scenario)


def test_a_revision_without_a_salience_keeps_the_stored_salience():
    """PR #4797 review: the chronicle never re-scores a stored id (SalienceBook._score skips it), so a revision
    arrives with salience NULL. It must keep the stored rank, not erase it."""
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row(status="timeout", timeline=_tl("accepted", "timeout")))
        await _store(pool, first, salience=0.6)
        await _store(pool, S.embodied_action(_row(status="completed", reason="applied_output_ttl_elapsed",
                                                  timeline=_tl("accepted", "timeout", "completed"),
                                                  stored_at=T + timedelta(minutes=1))), salience=None)
        after = await _get(pool, first.event_id)
        assert after["verdict"] == "completed" and after["salience"] == 0.6

    with_db(scenario)


def test_a_label_wording_change_alone_is_not_a_revision():
    """PR #4797 review: a deploy that only rewords the label must not mark every re-read drive revised."""
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row())
        await _store(pool, first)
        await _age_ingested(pool, first.event_id)
        before = await _get(pool, first.event_id)
        reworded = first.model_copy(update={"label": "new wording for the same drive"})
        await _store(pool, reworded)
        after = await _get(pool, first.event_id)
        assert after["label"] == before["label"] and after["ingested_at"] == before["ingested_at"]
        assert "supersedes" not in after["payload_json"]
        # A data change still rewrites the label with it.
        await _store(pool, S.embodied_action(_row(motion_observed=False, witness_reason="witnessed")))
        assert "witness saw no motion" in (await _get(pool, first.event_id))["label"]

    with_db(scenario)


def test_a_moved_stored_at_alone_moves_only_the_stored_available_time():
    """sql-writer moved stored_at with no data change: not a revision (no new words, no new ingest time), but the
    stored available_at follows, so the chronicle's moved-row test stops seeing the row as moved."""
    from orion.temporal_self import sources as S

    async def scenario(pool):
        first = S.embodied_action(_row())
        await _store(pool, first)
        await _age_ingested(pool, first.event_id)
        before = await _get(pool, first.event_id)
        moved = S.embodied_action(_row(stored_at=T + timedelta(minutes=9)))
        await _store(pool, moved, late=True)
        after = await _get(pool, first.event_id)
        assert after["label"] == before["label"] and after["ingested_at"] == before["ingested_at"]
        assert after["payload_json"]["available_at"] == moved.payload["available_at"]
        assert "supersedes" not in after["payload_json"] and after["late_unfolded"] is False

    with_db(scenario)


def test_a_revised_old_drive_is_not_pushed_out_of_the_now_by_two_newer_drives():
    """PR #4797 review, question 4: the now keeps at most NOW_MAX_PER_ORGAN rows per kind. A drive revised by a late
    witness after two newer drives were felt must still be offered, even when it is the oldest and its first-store
    salience is the lowest: NOW_CANDIDATES_SQL and build_now's fair order both put a revised row first in its kind."""
    from datetime import datetime as _dt

    from app.temporal_self_store import ExperienceStore
    from orion.integration.organs import load_organs
    from orion.schemas.temporal_self import NOW_MAX_PER_ORGAN
    from orion.temporal_self import sources as S
    from orion.temporal_self.now import build_now

    async def scenario(pool):
        old = S.embodied_action(_row(action_id="a-old"))
        await _store(pool, old, salience=0.1)
        await _age_ingested(pool, old.event_id)  # felt an hour ago
        for i, (aid, sal) in enumerate((("a-mid", 0.8), ("a-new", 0.9)), start=1):
            await _store(pool, S.embodied_action(_row(action_id=aid, started_at=T + timedelta(minutes=i),
                                                      ended_at=T + timedelta(minutes=i, milliseconds=300),
                                                      stored_at=T + timedelta(minutes=i, seconds=2))), salience=sal)
        await _store(pool, S.embodied_action(_row(action_id="a-old", motion_observed=False,
                                                  witness_reason="witnessed", stored_at=T + timedelta(minutes=5))))
        now = _dt.now(timezone.utc)
        rows, total = await ExperienceStore(pool).candidates(since=now - timedelta(minutes=30),
                                                             as_of=now + timedelta(minutes=1), own_kinds=[],
                                                             per_kind=NOW_MAX_PER_ORGAN)
        assert total == 3
        ids = [r["event_id"] for r in rows]
        # The revision survives the per-kind cut; of the rest the higher salience (a-new, 0.9) keeps the other seat.
        assert sorted(ids) == sorted([old.event_id, "embodied_action:a-new"]) and len(ids) == NOW_MAX_PER_ORGAN
        shown = build_now(rows, "prime", since=now - timedelta(minutes=30), as_of=now, shown_id="s1",
                          registry=load_organs(), candidates_total=total)
        body = [i for i in shown.items if i.source_kind == "embodied_action"]
        assert body[0].event_id == old.event_id and body[0].label.startswith("revised: ")
        assert "witness saw no motion" in body[0].label

    with_db(scenario)
