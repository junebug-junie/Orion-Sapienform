"""orion_day.letter end to end on real Postgres: real checkpoints, the real run registry, the REAL
GPU pool in process, the real orion_day_letter migration and the real store.

The run holds an agent hold for its ONE letter turn (living Prime Part 3: the turn carries it), the
hold is released before persist, the letter row lands once with the letter and its threads in separate
columns, the checkpoint carries only the slim brief, and a second run for the same day writes nothing."""
from __future__ import annotations

import asyncio
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_orion_day_graph import CARRY, LETTER, NOTE, make_brief
from orion.orion_day.brief import build_orion_day_request
from orion.schemas.durable_run import CuriosityTurnResultV1
from orion.schemas.orion_day import (
    ORION_DAY_LETTER_SESSION_ID, OrionDayLetterSourcesV1, orion_day_journal_entry_id,
)

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

MIGRATION = Path(__file__).resolve().parents[2] / "orion-sql-db" / "manual_migration_orion_day_letter_v1.sql"


def attach_letter_io(rt, gpu):
    """The runner's two real seams for this workflow (the Hub turn RPC and the journal), recorded."""
    rt.runner.turns = []
    rt.runner.journals = []

    async def run_turn(req):
        [hold] = [h for h in gpu.leases(holder=f"durable-runs:{rt._current}") if h["status"] == "granted"]
        rt.runner.turns.append((req, hold["lease_id"]))
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text=LETTER, ok=True)

    async def publish_journal(entry):
        rt.runner.journals.append(entry)
        return entry.entry_id

    rt.runner._run_turn = run_turn
    rt.runner._publish_journal = publish_journal


INPUT_MIGRATION = MIGRATION.with_name("manual_migration_orion_letter_input_v1.sql")


async def migrate(pool):
    async with pool.connection() as conn:
        await conn.execute(MIGRATION.read_text(), prepare=False)
        await conn.execute(INPUT_MIGRATION.read_text(), prepare=False)


def request_for(attempt: int):
    brief = make_brief()
    return build_orion_day_request(brief, attempt=attempt,
                                   deadline_at=datetime.now(timezone.utc) + timedelta(hours=2))


def test_letter_run_holds_the_agent_card_for_its_one_turn_and_persists_once():
    async def scenario(pool, saver, store):
        await migrate(pool)
        await migrate(pool)  # idempotent
        rt = runtime(pool, saver, store)
        await rt.gpu.boot()
        attach_letter_io(rt, rt.gpu)
        req = request_for(1)
        rt._current = req.run_id
        await rt.submit(req)
        await rt._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"

        # One turn, under the run's own hold, in the letter session.
        [(turn, hold_id)] = rt.runner.turns
        assert turn.gpu_lease.lease_id == hold_id and turn.gpu_lease.role == "agent"
        assert turn.session_id == ORION_DAY_LETTER_SESSION_ID and turn.require_lookup is False
        [hold] = rt.gpu.leases(holder=f"durable-runs:{req.run_id}")
        assert hold["status"] == "released"

        async with pool.connection() as conn:
            row = await (await conn.execute("SELECT * FROM orion_day_letter WHERE letter_date=%s",
                                            (date(2026, 9, 29),))).fetchone()
        assert row["run_id"] == req.run_id
        assert row["note_md"] == NOTE.strip() and row["carry_forward_md"] == CARRY
        assert row["carry_forward_expires_at"] is None
        assert row["journal_entry_id"] == orion_day_journal_entry_id("2026-09-29")
        sources = OrionDayLetterSourcesV1.model_validate(row["sources"])
        assert sources.turn_correlation_id == turn.correlation_id
        [entry] = rt.runner.journals
        assert entry.body == NOTE.strip() and entry.trigger_kind == "orion_day_letter"

        # The checkpoint keeps the slim brief; the full brief lives once in the request row.
        snap = await rt._graph_for("orion_day.letter").aget_state(rt.config(req.run_id))
        assert "material" not in snap.values["brief"] and "llm_view" not in snap.values["brief"]
        stored = (await store.get_run(req.run_id))["request"]["brief"]
        assert "material" in stored and "llm_view" in stored

        completed = next(e for e in await store.history(req.run_id) if e["event"] == "run.completed")
        assert completed["detail"]["line"] == "orion_day" and completed["detail"]["persisted"] is True
        status = await rt.status(req.run_id)
        assert status["orion_day"]["persisted"] is True and status["orion_day"]["letter_date"] == "2026-09-29"
        assert status["orion_day"]["turn_correlation_id"] == turn.correlation_id
        # The exact keys Prime's settle reads (orion/prime/day_letter.py run_outcome).
        from orion.prime.day_letter import run_outcome

        produced, _note, detail = run_outcome(status)
        assert produced is True and detail["persist_outcome"] == "written" and detail["threads"]
        assert status["orion_day"]["threads"]

        # A second attempt for the same day: completes, writes nothing, republishes the same journal entry.
        again = request_for(2)
        rt._current = again.run_id
        await rt.submit(again)
        await rt._drive(await store.get_run(again.run_id))
        assert (await store.get_run(again.run_id))["terminal"] == "completed"
        done = next(e for e in await store.history(again.run_id) if e["event"] == "run.completed")
        assert done["detail"]["persist_outcome"] == "already_written"
        assert done["detail"]["existing_run_id"] == req.run_id
        first, second = rt.runner.journals
        assert second.model_dump() == first.model_dump()
        async with pool.connection() as conn:
            count = await (await conn.execute("SELECT count(*) AS n FROM orion_day_letter")).fetchone()
        assert count["n"] == 1
        await rt.close()
    asyncio.run(with_database(scenario))


class Crash(BaseException):
    """A process death mid-node: escapes every except Exception, leaves the checkpoint behind."""


def test_restart_mid_turn_replays_the_letter_turn_and_persists_once():
    """AdmissionRuntime._recover with WORK_NODES[orion_day.letter] = {write_letter}: a driver dies inside
    the letter turn while holding the hold; the next driver fences it and replays the turn."""
    async def scenario(pool, saver, store):
        await migrate(pool)
        gpu = await InProcessPool().boot()
        rt = runtime(pool, saver, store, gpu=gpu)
        attach_letter_io(rt, gpu)

        async def dies_in_turn(req):
            raise Crash()

        rt.runner._run_turn = dies_in_turn
        req = request_for(1)
        rt._current = req.run_id
        await rt.submit(req)
        with pytest.raises(Crash):
            await rt._drive(await store.get_run(req.run_id))
        snap = await rt._graph_for("orion_day.letter").aget_state(rt.config(req.run_id))
        assert snap.next == ("write_letter",) and snap.values["lease"]

        rt2 = runtime(pool, saver, store, gpu=gpu)
        attach_letter_io(rt2, gpu)
        rt2._current = req.run_id
        await rt2._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        assert len(rt2.runner.turns) == 1
        final = await rt2._graph_for("orion_day.letter").aget_state(rt2.config(req.run_id))
        assert final.values["turn_fence"] == 1  # the dead driver's attempt was fenced
        async with pool.connection() as conn:
            row = await (await conn.execute("SELECT note_md FROM orion_day_letter")).fetchone()
        assert row["note_md"] == NOTE.strip()
        await rt.close()
        await rt2.close()
    asyncio.run(with_database(scenario))


def stored_row(run_id):
    b = make_brief()
    return {"letter_date": b.letter_date, "run_id": run_id, "window_start": b.window_start, "window_end": b.window_end,
            "note_md": NOTE, "carry_forward_md": CARRY, "material": {}, "sources": {}, "journal_entry_id": "j",
            "created_at": b.window_end, "carry_forward_expires_at": None}


def test_only_the_letter_that_wins_its_day_marks_the_inputs_it_was_shown():
    """Real SQL: the day's window, a losing run that marks nothing, and the winner marking exactly its own ids."""
    async def scenario(pool, saver, store):
        await migrate(pool)
        from app.orion_day_store import LETTER_INPUTS_MAX, persist_letter, read_letter_inputs

        end = make_brief().window_end
        async with pool.connection() as conn:
            for cid, at in (("old", end - timedelta(days=3, seconds=1)), ("first", end - timedelta(days=2)),
                            ("last", end - timedelta(seconds=1)), ("tomorrow", end)):
                await conn.execute("INSERT INTO orion_letter_input (correlation_id, source, ref, reply_text, stored_at) "
                                   "VALUES (%s, 'attention_win', 'intention:x', 'r', %s)", (cid, at))
        assert [r["correlation_id"] for r in await read_letter_inputs(pool, end)] == ["first", "last"]
        assert LETTER_INPUTS_MAX >= 2

        won = await persist_letter(pool, stored_row("winner"), ["first"])
        assert won["run_id"] == "winner" and won["inputs_mark_error"] is None
        assert (await persist_letter(pool, stored_row("loser"), ["last"]))["run_id"] == "winner"
        assert [r["correlation_id"] for r in await read_letter_inputs(pool, end)] == ["last"]
        async with pool.connection() as conn:
            used = await (await conn.execute("SELECT correlation_id FROM orion_letter_input "
                                             "WHERE used_by_letter_date = %s", (date(2026, 9, 29),))).fetchall()
        assert [r["correlation_id"] for r in used] == ["first"]
    asyncio.run(with_database(scenario))


def test_a_mark_the_database_refuses_never_takes_the_letter_back(monkeypatch):
    """Real SQL: the mark fails inside the letter's own transaction. The letter stays, the inputs stay unused for the
    next letter, and the caller gets the reason."""
    async def scenario(pool, saver, store):
        await migrate(pool)
        from app import orion_day_store

        end = make_brief().window_end
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO orion_letter_input (correlation_id, source, ref, reply_text, stored_at) "
                               "VALUES ('c-1', 'attention_win', 'intention:x', 'r', %s)", (end - timedelta(hours=1),))
        broken = orion_day_store.MARK_INPUTS_SQL.replace("SET used_by_letter_date", "SET no_such_column")
        assert broken != orion_day_store.MARK_INPUTS_SQL
        monkeypatch.setattr(orion_day_store, "MARK_INPUTS_SQL", broken)
        stored = await orion_day_store.persist_letter(pool, stored_row("r-1"), ["c-1"])
        assert stored["run_id"] == "r-1" and stored["inputs_mark_error"].startswith("UndefinedColumn")
        async with pool.connection() as conn:
            letters = await (await conn.execute("SELECT run_id FROM orion_day_letter")).fetchall()
        assert [r["run_id"] for r in letters] == ["r-1"]
        assert [r["correlation_id"] for r in await orion_day_store.read_letter_inputs(pool, end)] == ["c-1"]
        # The same run comes back (a crash after the commit, a journal retry): the mark is tried again and said again.
        again = await orion_day_store.persist_letter(pool, stored_row("r-1"), ["c-1"])
        assert again["run_id"] == "r-1" and again["inputs_mark_error"].startswith("UndefinedColumn")
        # Another run for the same day is told nothing about the mark, and marks nothing.
        other = await orion_day_store.persist_letter(pool, stored_row("r-2"), ["c-1"])
        assert other["run_id"] == "r-1" and "inputs_mark_error" not in other
        # Once the database allows the mark, the same run's next pass repairs it.
        monkeypatch.undo()
        healed = await orion_day_store.persist_letter(pool, stored_row("r-1"), ["c-1"])
        assert healed["run_id"] == "r-1" and healed["inputs_mark_error"] is None
        assert await orion_day_store.read_letter_inputs(pool, end) == []
    asyncio.run(with_database(scenario))


def test_a_mark_that_fails_for_any_other_reason_takes_the_letter_back_so_both_are_retried(monkeypatch):
    """Real SQL. A dropped connection: psycopg leaves the transaction block with no COMMIT and no error of its own, so
    a swallowed error there would report a letter that was never stored. A cancelled statement: the connection lives,
    and the letter must not commit without its mark when a retry would make both."""
    import psycopg

    where = " WHERE %s::date IS NOT NULL AND %s::text[] IS NOT NULL"
    failures = (("SELECT pg_terminate_backend(pg_backend_pid())" + where, psycopg.OperationalError),
                ("SELECT pg_cancel_backend(pg_backend_pid()), pg_sleep(5)" + where, psycopg.errors.QueryCanceled))

    async def scenario(pool, saver, store):
        await migrate(pool)
        from app import orion_day_store

        end = make_brief().window_end
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO orion_letter_input (correlation_id, source, ref, reply_text, stored_at) "
                               "VALUES ('c-1', 'attention_win', 'intention:x', 'r', %s)", (end - timedelta(hours=1),))
        real = orion_day_store.MARK_INPUTS_SQL
        for sql, error in failures:
            monkeypatch.setattr(orion_day_store, "MARK_INPUTS_SQL", sql)
            with pytest.raises(error):
                await orion_day_store.persist_letter(pool, stored_row("r-1"), ["c-1"])
            async with pool.connection() as conn:
                assert await (await conn.execute("SELECT run_id FROM orion_day_letter")).fetchall() == []
        monkeypatch.setattr(orion_day_store, "MARK_INPUTS_SQL", real)
        retried = await orion_day_store.persist_letter(pool, stored_row("r-1"), ["c-1"])
        assert retried["run_id"] == "r-1" and retried["inputs_mark_error"] is None
        assert await orion_day_store.read_letter_inputs(pool, end) == []
    asyncio.run(with_database(scenario))


def test_migration_refuses_a_merged_note():
    async def scenario(pool, saver, store):
        await migrate(pool)
        from psycopg.errors import CheckViolation
        from psycopg.types.json import Jsonb

        async with pool.connection() as conn:
            with pytest.raises(CheckViolation):
                await conn.execute(
                    "INSERT INTO orion_day_letter (letter_date, run_id, window_start, window_end, note_md, "
                    "carry_forward_md, material) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (date(2026, 9, 28), "r", datetime(2026, 9, 28, 6, tzinfo=timezone.utc),
                     datetime(2026, 9, 29, 6, tzinfo=timezone.utc), "same", "same", Jsonb({})))
    asyncio.run(with_database(scenario))
