"""scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql on a real Postgres, read as Orion's own role.

What must hold: an act's marks are covered while Orion is asked about it, and only then; they come back after the answer, and
after cover_until with no answer; every other act, and every column that is no mark, reads as stored; the replica's numbers are
covered and its plans stay absent; with an empty table nothing is covered. Then the same rule on GET /acts/<id>.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does)."""
from __future__ import annotations

import asyncio
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("psycopg")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402

from app import look_back_marks as marks  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

SQL_DIR = ROOT / "scripts" / "sql"
NEW = (SQL_DIR / "2026-12-29_orion_scope_marks_covered_while_looking_back.sql").read_text()
OLD = (SQL_DIR / "2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql").read_text()
# The live columns, their order and types (pg_dump --schema-only, 2026-12-29). CREATE OR REPLACE VIEW checks both.
ACTS = """act_id varchar PRIMARY KEY, parent_act_id varchar, trace_id varchar, level varchar, actor varchar, verb varchar, object_ref text,
 test_before text, signal_id varchar, direction varchar, horizon_sec double precision, expect_basis text, predicted double precision,
 predicted_n integer, cold_start boolean, goal_ref text, workspace_ref text, session_id varchar, correlation_id varchar,
 opened_at timestamptz, horizon_at timestamptz, open_event_id varchar, cost_json jsonb, outcome_value double precision,
 outcome_source varchar, outcome_note text, error double precision, surprise_nats double precision, surprise_kind text,
 outcome_row_id varchar, closed_at timestamptz, close_event_id varchar, created_at timestamptz, updated_at timestamptz"""
USE = """act_id varchar PRIMARY KEY, actor varchar, verb varchar, started_at timestamptz, link_status varchar, link_path text, output_ref text,
 used boolean, first_use_at timestamptz, site text, evidence_ref text, arc_id text, arc_evidence_n integer, decision_id text,
 window_end timestamptz, window_closed boolean, refreshed_at timestamptz"""
NUMBERS = ("outcome_value", "predicted", "error", "surprise_nats", "surprise_kind")
AT = datetime(2026, 12, 20, tzinfo=timezone.utc)
A_NOTE, A_MARK = "act_" + "a" * 24, "act_" + "b" * 24
MARK = "unused: output was observable, no other organ used it before horizon"


def row(act_id, actor="prime", *, ref=None, source="producer", note="settled: it held", test_before=None):
    return dict(act_id=act_id, actor=actor, verb="predict", object_ref=ref, test_before=test_before, outcome_value=1.0, predicted=0.7,
                error=0.3, surprise_nats=0.36, surprise_kind="surprisal", outcome_source=source, outcome_note=note, opened_at=AT, closed_at=AT)


ROWS = [row(A_NOTE), row(A_MARK, "thought.painting", source="resolver", note=MARK), row("other", source="resolver", note=MARK),
        row("late", source="expired", note="past its horizon"),
        row("replica", "curiosity.replica", note="answered Prime's focus f1: support (treated, delivered)", test_before="holdback:treated"),
        row("plan", "curiosity.replica", ref="curiosity_replica_plan:p1")]


@pytest.fixture
def db():
    with psycopg.connect(DSN, autocommit=True, row_factory=dict_row, options="-c search_path=public") as conn:
        clean = ("DROP VIEW IF EXISTS orion_scope.act_downstream_use; DROP VIEW IF EXISTS orion_scope.grammar_acts CASCADE;"
                 "DROP TABLE IF EXISTS public.look_back_open, public.act_downstream_use, public.grammar_acts CASCADE")
        for role in ("orion_readonly", "orion_durable_runs", "orion_hub"):
            conn.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        conn.execute(clean)
        conn.execute(f"CREATE TABLE public.grammar_acts ({ACTS}); CREATE TABLE public.act_downstream_use ({USE});"
                     "GRANT SELECT ON public.grammar_acts, public.act_downstream_use TO orion_readonly")
        for r in ROWS:
            conn.execute(f"INSERT INTO public.grammar_acts ({', '.join(r)}) VALUES ({', '.join('%s' for _ in r)})", list(r.values()))
            conn.execute("INSERT INTO public.act_downstream_use (act_id, link_status, link_path, output_ref, used, first_use_at, site, evidence_ref,"
                         " window_closed) VALUES (%s, 'linked', 'p', 'o', true, %s, 'orion-hub', 'e', true)", (r["act_id"], AT))
        conn.execute(OLD)
        yield conn
        conn.execute("RESET ROLE")
        conn.execute(clean)


def as_orion(db, sql):
    """Read by the unqualified name, as Orion's login does (search_path = orion_scope, public)."""
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_readonly")
        db.execute("SET LOCAL search_path = orion_scope, public")
        return {r["act_id"]: r for r in db.execute(sql).fetchall()}


def acts(db):
    return as_orion(db, "SELECT * FROM grammar_acts")


def use(db):
    return as_orion(db, "SELECT * FROM act_downstream_use")


def open_(db, act_id, minutes):
    db.execute("INSERT INTO public.look_back_open (act_id, cover_until) VALUES (%s, now() + make_interval(mins => %s))", (act_id, minutes))


def test_with_nothing_open_only_the_replica_numbers_differ_from_the_view_before_it(db):
    before, before_use = acts(db), use(db)
    db.execute(NEW)
    db.execute(NEW)                          # a second run changes nothing
    after = acts(db)
    assert list(after[A_NOTE]) == list(before[A_NOTE])          # the same columns in the same order
    assert "plan" not in after and "plan" not in before
    assert after.pop("replica") == {**before.pop("replica"), **dict.fromkeys(NUMBERS)}
    assert after == before and use(db) == before_use


def test_an_open_act_is_covered_and_no_other_one(db):
    before = acts(db)
    db.execute(NEW)
    open_(db, A_NOTE, 30), open_(db, A_MARK, 30)
    after, used = acts(db), use(db)
    assert after[A_NOTE] == {**before[A_NOTE], **dict.fromkeys(NUMBERS)}         # Orion's own closing words stay
    covered = after[A_MARK]
    assert covered == {**before[A_MARK], **dict.fromkeys(NUMBERS), "outcome_source": None, "outcome_note": marks.NOTE_COVERED}
    assert after["other"] == before["other"] and after["late"] == before["late"] and "plan" not in after
    for i in (A_NOTE, A_MARK):
        assert used[i]["used"] is used[i]["first_use_at"] is used[i]["site"] is used[i]["evidence_ref"] is None
        assert used[i]["link_status"] == "covered_while_looking_back"
    assert used["other"]["used"] is True and used["other"]["link_status"] == "linked"


def test_the_marks_come_back_after_the_answer_and_after_the_time_is_up(db):
    before, before_use = acts(db), use(db)
    db.execute(NEW)
    open_(db, A_MARK, 30), open_(db, "late", -1)
    assert acts(db)["late"] == before["late"] and use(db)["late"] == before_use["late"]
    assert acts(db)[A_MARK] != before[A_MARK]
    db.execute("DELETE FROM public.look_back_open WHERE act_id = %s", (A_MARK,))
    assert acts(db)[A_MARK] == before[A_MARK] and use(db)[A_MARK] == before_use[A_MARK]


def test_orion_cannot_read_round_the_views_and_the_service_can_write_the_table(db):
    db.execute(NEW)
    for sql in ("SELECT * FROM public.grammar_acts", "SELECT * FROM public.act_downstream_use", "SELECT * FROM public.look_back_open"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            as_orion(db, sql)
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_durable_runs")
        db.execute(marks.OPEN_SQL, {"ids": [A_NOTE], "until": datetime.now(timezone.utc) + timedelta(hours=1)})
        assert db.execute(marks.IS_OPEN_SQL, {"id": A_NOTE}).fetchone()
        db.execute(marks.CLOSE_SQL, {"ids": [A_NOTE]})
    assert db.execute("SELECT count(*) AS n FROM public.look_back_open").fetchone()["n"] == 0


def test_the_join_is_one_lookup_by_key_and_adds_no_row(db):
    db.execute(NEW)
    with db.transaction():
        db.execute("SET LOCAL enable_seqscan = off")
        plan = "\n".join(r["QUERY PLAN"] for r in db.execute(f"EXPLAIN SELECT * FROM orion_scope.grammar_acts WHERE act_id = '{A_MARK}'").fetchall())
    assert "look_back_open_pkey" in plan and "grammar_acts_pkey" in plan
    assert db.execute("SELECT count(*) AS n FROM orion_scope.grammar_acts").fetchone()["n"] == len(ROWS) - 1


def test_the_service_covers_and_uncovers_and_the_lookup_says_what_the_view_says(db, monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", DSN)
    from app import main as app_main

    db.execute(NEW)

    async def scenario():
        async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False,
                                       kwargs={"autocommit": True, "row_factory": dict_row, "options": "-c search_path=public"}) as pool:
            monkeypatch.setattr(app_main, "_checkpointer_cm", pool)
            stored = await app_main.act_by_id(A_MARK)
            assert await marks.cover(pool, [A_MARK], datetime.now(timezone.utc) + timedelta(hours=1))
            shown, seen = await app_main.act_by_id(A_MARK), acts(db)[A_MARK]
            for k in (*NUMBERS, "outcome_source", "outcome_note"):
                assert shown[k] == seen[k] != stored[k], k
            assert (await app_main.act_by_id(A_NOTE))["outcome_value"] == 1.0
            await marks.uncover(pool, [A_MARK])
            assert await app_main.act_by_id(A_MARK) == stored
            db.execute("DROP TABLE public.look_back_open CASCADE")      # the SQL not applied: says so, covers nothing, breaks nothing
            assert await marks.cover(pool, [A_MARK], datetime.now(timezone.utc)) is False
            await marks.uncover(pool, [A_MARK])
            assert await app_main.act_by_id(A_MARK) == stored
    asyncio.run(scenario())


def test_the_view_and_the_lookup_name_the_same_fields_notes_and_words():
    body = "\n".join(line for line in NEW.splitlines() if not line.lstrip().startswith("--"))
    assert tuple(sorted(marks.COVERED)) == tuple(sorted(NUMBERS))
    assert body.count(f"'{marks.NOTE_COVERED}'") == 1
    assert set(re.findall(r"outcome_source IN \(([^)]*)\)", body)) == {", ".join(f"'{s}'" for s in marks.AUTOMATIC_SOURCES)}
