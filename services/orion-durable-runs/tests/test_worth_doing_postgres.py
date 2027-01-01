"""Which past concern Prime is asked about, and the rows of what was said (app/mind_answers.py), on real Postgres. Needs ORION_ADMISSION_TEST_DSN.
Every row is invented."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")
sys.path.insert(0, str(Path(__file__).parent))

import psycopg  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402
from test_look_back_sheets_postgres import NOW, TABLES  # noqa: E402

os.environ.setdefault("POSTGRES_URI", "postgresql://unused/unused")  # app.main reads its settings when it is imported

from app import main, mind_answers as ma  # noqa: E402
from orion.look_back import core  # noqa: E402
from orion.prime.worth_doing import WorthDoingAnswerV1  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
MIGRATION = Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_mind_answer_v1.sql"


def act(conn, i, days, *, verb="predict", goal=None, ref=None, closed=True, words=True, note="settled: it lives"):
    at = NOW - timedelta(days=days)
    conn.execute("INSERT INTO grammar_acts VALUES (%s, 'prime', %s, %s, %s, 'c', %s, %s, 'producer', %s)",
                 (i, verb, ref or f"concern:{i}", goal, at, at + timedelta(hours=1) if closed else None, note))
    if words:
        conn.execute("INSERT INTO personality_choice VALUES ('prime', %s, %s, NULL)", (at, Jsonb([{"key": i, "text": f"What about {i}?"}])))


def world(tmp_path, scenario, *, migrate=True):
    schema = f"t_{uuid4().hex[:8]}"
    options = {"options": f"-c search_path={schema}", "row_factory": dict_row, "autocommit": True}
    with psycopg.connect(DSN, **options) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        try:
            conn.execute(TABLES)
            if migrate:
                conn.execute(MIGRATION.read_text(), prepare=False)

            async def run():
                async with AsyncConnectionPool(DSN, min_size=1, max_size=2, kwargs=options, open=False) as pool:
                    await scenario(conn, pool, lambda now=NOW: ma.past_act(pool, tmp_path, now))
            asyncio.run(run())
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def said(act_id, thought, answer="not_answered", at=NOW):
    return WorthDoingAnswerV1(thought_id=thought, source_ref=f"act:{act_id}", answer=answer, answered_at=at)


def test_the_newest_one_that_the_look_back_leaves_alone_with_facts_and_no_mark(tmp_path):
    async def scenario(conn, pool, ask):
        assert (await ask()).reason == "nothing_to_ask"
        for i, days, more in (("young", 5, {}), ("edge", 10, {}), ("other", 12, {"verb": "infer"}), ("want", 12, {"goal": "want:w"}), ("open", 12, {"closed": False}),
                              ("plan", 12, {"ref": "curiosity_replica_plan:p"}), ("drawn", 12, {}), ("chosen", 12, {}), ("wordless", 12, {"words": False}),
                              ("good", 14, {}), ("older", 20, {}), ("too_old", 90, {})):
            act(conn, i, days, **more)
        (tmp_path / core.CHOICES_FILE).write_text(core.LookBackChoiceV1(act_id="chosen", family="concern", chosen_on="2027-03-08",
                                                                        written_at=NOW.isoformat()).model_dump_json() + "\n")
        sheet = core.SheetV1(kind="x", when="x", meant="x", came="x")
        core.save_day(tmp_path, core.LookBackDayV1(day="2027-03-08", seed="s", drawn_at=NOW.isoformat(), cover_until=NOW.isoformat(), eligible={}, skipped={},
                                                   items=[core.DayItemV1(n=1, act_id="drawn", family="concern", act_at=NOW.isoformat(), chosen_by="random", sheet=sheet)]))
        got = (await ask()).act
        assert got.source_ref == "act:good" and got.about == "What about good?" and got.came.startswith("It closed on ")
        assert "settled" not in json.dumps(got.model_dump()), "how code judged it is not in it"
    world(tmp_path, scenario)


def test_two_silences_or_one_answer_close_it_and_one_is_asked_a_day(tmp_path):
    async def scenario(conn, pool, ask):
        act(conn, "a", 14), act(conn, "b", 20)
        assert await ma.store_act_answer(pool, said("a", "t1")) is True
        assert await ma.store_act_answer(pool, said("a", "t1", "keep")) is False, "one row for a thought, and the first stays"
        assert (await ask()).reason == "asked_today"
        day2, day3 = NOW + timedelta(hours=25), NOW + timedelta(hours=50)
        assert (await ask(day2)).act.source_ref == "act:a"
        assert await ma.store_act_answer(pool, said("a", "t2", at=day2)) is True
        assert await ma.store_act_answer(pool, said("a", "t3", "keep", at=day2)) is False, "nothing is asked a third time"
        assert (await ask(day3)).act.source_ref == "act:b"
        assert await ma.store_act_answer(pool, said("b", "t4", "not_sure", at=day3)) is True
        assert (await ask(day3 + timedelta(hours=25))).reason == "nothing_to_ask"
        rows = conn.execute("SELECT run_id, shown_count, answer, about_ref = source_ref AS same, pursue FROM mind_answer ORDER BY run_id").fetchall()
        assert [tuple(r.values()) for r in rows] == [("t1", 1, "not_answered", True, False), ("t2", 2, "not_answered", True, False), ("t4", 1, "not_sure", True, False)]
    world(tmp_path, scenario)


def test_without_the_look_back_directory_or_the_table_nothing_is_asked(tmp_path, monkeypatch):
    async def scenario(conn, pool, ask):
        act(conn, "a", 14)
        assert (await ma.past_act(pool, tmp_path / "gone", NOW)).reason == "look_back_unread"
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        monkeypatch.setattr(main._settings, "look_back_ledger_dir", str(tmp_path))
        for call in (main.prime_worth_doing(), main.prime_worth_doing_answer(said("a", "t").model_dump(mode="json"))):
            with pytest.raises(HTTPException) as exc:
                await call
            assert exc.value.status_code == 503 and "manual_migration_mind_answer_v1.sql" in exc.value.detail
        with pytest.raises(HTTPException) as exc:
            await main.prime_worth_doing_answer({"thought_id": "t"})
        assert exc.value.status_code == 422
    world(tmp_path, scenario, migrate=False)


def test_off_both_roads_are_closed():
    assert main._settings.way_round_answers_enabled is False
    with pytest.raises(HTTPException) as exc:
        main._way_round_answers_are_on()
    assert exc.value.status_code == 404
    roads = [r for r in main.app.routes if getattr(r, "path", "") == "/prime/worth-doing"]
    assert len(roads) == 2 and all(any(d.call is main._way_round_answers_are_on for d in r.dependant.dependencies) for r in roads)
