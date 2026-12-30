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
from scripts.check_orion_readonly_view_live import COVER_RUN_LIVE_SQL  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

SQL_DIR = ROOT / "scripts" / "sql"
NEW = (SQL_DIR / "2026-12-29_orion_scope_marks_covered_while_looking_back.sql").read_text()
RUN = (SQL_DIR / "2026-12-30_orion_scope_cover_the_run_of_a_concern.sql").read_text()
OLD = (SQL_DIR / "2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql").read_text()
_COOLING = (SQL_DIR / "2026-12-24_hide_cooling_arm_markers.sql").read_text()
#: The two views of that file that the new one replaces.
HIDE = _COOLING[_COOLING.index("CREATE OR REPLACE VIEW orion_scope.substrate"):_COOLING.index("CREATE OR REPLACE VIEW orion_scope.attention_loop")]
RUNS = """run_id text PRIMARY KEY, completed_at timestamptz, turn_ok boolean, realized_nats double precision, unknown_reason text, n_tested integer,
 n_moved integer, n_formed integer, n_moved_untested integer, n_unattributed integer, n_invalid_confidence integer, per_prior jsonb,
 revision_agreement double precision"""
OUTCOMES = """id bigint PRIMARY KEY, dispatch_id text, dispatch_frame_id text, feedback_frame_id text, dispatch_kind text, target_id text, signal_id text,
 direction text, observed_at timestamptz, created_at timestamptz, baseline double precision, observed_after double precision,
 observed_delta double precision, predicted_delta double precision, prediction_error double precision, surprise_nats double precision,
 posterior_mean double precision, posterior_variance double precision, posterior_n integer, co_predictors integer, latency_ms double precision,
 claim_upheld boolean, arm text, baseline_bin smallint, frame_dispatch_count integer, surprise_kind text"""
SELF_EVENT = """event_id text PRIMARY KEY, day_id text, occurred_at timestamptz, source_kind text, source_table text, source_ref text,
 correlation_id text, subject_ref text, related_refs text[], label text, verdict text, payload_json jsonb, ingested_at timestamptz,
 late_unfolded boolean, salience double precision, surprise_nats double precision"""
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
        clean = "DROP TABLE IF EXISTS " + ", ".join(f"public.{t}" for t in (
            "look_back_open", "act_downstream_use", "grammar_acts", "curiosity_run_outcomes", "substrate_action_outcomes", "temporal_self_event")) + " CASCADE"
        for role in ("orion_readonly", "orion_durable_runs", "orion_hub"):
            conn.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        conn.execute(clean)
        conn.execute(f"CREATE TABLE public.grammar_acts ({ACTS}); CREATE TABLE public.act_downstream_use ({USE});"
                     f"CREATE TABLE public.curiosity_run_outcomes ({RUNS}); CREATE TABLE public.substrate_action_outcomes ({OUTCOMES});"
                     f"CREATE TABLE public.temporal_self_event ({SELF_EVENT});"
                     "GRANT SELECT ON public.grammar_acts, public.act_downstream_use, public.curiosity_run_outcomes TO orion_readonly;"
                     "GRANT SELECT ON public.grammar_acts TO orion_durable_runs")
        for r in ROWS:
            conn.execute(f"INSERT INTO public.grammar_acts ({', '.join(r)}) VALUES ({', '.join('%s' for _ in r)})", list(r.values()))
            conn.execute("INSERT INTO public.act_downstream_use (act_id, link_status, link_path, output_ref, used, first_use_at, site, evidence_ref,"
                         " window_closed) VALUES (%s, 'linked', 'p', 'o', true, %s, 'orion-hub', 'e', true)", (r["act_id"], AT))
        for i, (act, kind) in enumerate(((A_NOTE, "act:predict"), ("other", "act:predict"), (A_MARK, "self_regulate")), 1):
            conn.execute("INSERT INTO public.substrate_action_outcomes VALUES (%s,%s,'f','g',%s,'t','s','increase',%s,%s,1,2,3,4,5,6,7,8,9,10,11,true,'x',1,2,"
                         "'surprisal')", (i, act, kind, AT, AT))
            conn.execute("INSERT INTO public.temporal_self_event VALUES (%s,'d',%s,'action_outcome','substrate_action_outcomes',%s,'c','s','{}','l',"
                         "'claim_upheld=false',jsonb_build_object('act_id',%s::text,'dispatch_kind',%s::text,'surprise_nats',1,'prediction_error',2,"
                         "'surprise_kind','k','posterior_n',3,'base_rate',.5,'ended_at','e','arm','x'),%s,false,.5,1)", (f"ao:{i}", AT, str(i), act, kind, AT))
        conn.execute("INSERT INTO public.temporal_self_event (event_id, source_kind, verdict, payload_json, surprise_nats) VALUES"
                     " ('chat:1', 'chat', 'ok', jsonb_build_object('act_id', %s::text), 1)", (A_NOTE,))
        for run in ("r1", "r2"):
            conn.execute("INSERT INTO public.curiosity_run_outcomes VALUES (%s,%s,true,.31,null,2,1,1,0,0,0,"
                         """'[{"id": "p1", "before": 0.4, "after": 0.7, "nats": 0.31}, "odd"]', .5)""", (run, AT))
        conn.execute(OLD), conn.execute(HIDE)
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
    # "settled: ..." by Prime's loop and "unused: ..." by the resolver are both code's word on how it went
    for i in (A_NOTE, A_MARK):
        assert after[i] == {**before[i], **dict.fromkeys(NUMBERS), "outcome_source": marks.SOURCE_COVERED, "outcome_note": marks.NOTE_COVERED}
    assert after["other"] == before["other"] and after["late"] == before["late"] and "plan" not in after
    for i in (A_NOTE, A_MARK):
        assert used[i]["used"] is used[i]["first_use_at"] is used[i]["site"] is used[i]["evidence_ref"] is None
        assert used[i]["link_status"] == "covered_while_looking_back"
    assert used["other"]["used"] is True and used["other"]["link_status"] == "linked"


def test_the_view_and_the_lookup_keep_the_same_words_of_every_note(db):
    """Every shape a writer of the four families makes, on an open act: the view, the act lookup and the sheet's own_words agree."""
    from orion.look_back.tests.test_gather import real_notes

    db.execute(NEW)
    notes = [*((actor, note, own if actor == "prime" else None) for note, own in real_notes()
               for actor in ("prime", "durable.curiosity_investigate", "hub.outreach", "thought.painting"))]
    for i, (actor, note, _own) in enumerate(notes):
        db.execute("INSERT INTO public.grammar_acts (act_id, actor, verb, outcome_source, outcome_note) VALUES (%s, %s, 'v', 'producer', %s)", (f"n{i}", actor, note))
        open_(db, f"n{i}", 30)
    stored = {r["act_id"]: r for r in db.execute("SELECT * FROM public.grammar_acts").fetchall()}
    seen = acts(db)
    assert sum(own is not None for *_x, own in notes) == 3
    for i, (actor, note, own) in enumerate(notes):
        want = None if note is None else marks.NOTE_COVERED + (marks.OWN_WORDS_FOLLOW + own if own else "")
        assert seen[f"n{i}"]["outcome_note"] == marks.covered_row(stored[f"n{i}"])["outcome_note"] == want, (actor, note)


def copies(db):
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_readonly")
        db.execute("SET LOCAL search_path = orion_scope, public")
        return {t: {r[k]: r for r in db.execute(f"SELECT * FROM {t}").fetchall()} for t, k in (
            ("curiosity_run_outcomes", "run_id"), ("substrate_action_outcomes", "id"), ("temporal_self_event", "event_id"))}


def test_the_other_copies_of_the_marks_are_covered_for_the_open_act_only_and_come_back(db):
    run = "act_" + "c" * 24
    db.execute("GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly")
    db.execute("INSERT INTO public.grammar_acts (act_id, actor, verb, object_ref) VALUES (%s, 'durable.curiosity_investigate', 'infer', 'durable_run:r1')", (run,))
    before = copies(db)
    db.execute(NEW)
    assert copies(db) == before                                    # nothing open: the three read as they did
    # an act that is not on the ledger is covered too
    db.execute(marks.OPEN_SQL, {"ids": [A_NOTE, run, "not on the ledger"], "until": datetime.now(timezone.utc) + timedelta(hours=1)})
    assert {r["act_id"]: r["run_id"] for r in db.execute("SELECT * FROM public.look_back_open").fetchall()} == {
        A_NOTE: None, run: "r1", "not on the ledger": None}
    after = copies(db)
    runs, was = after["curiosity_run_outcomes"], before["curiosity_run_outcomes"]
    assert runs["r1"] == {**was["r1"], "realized_nats": None, "unknown_reason": marks.SOURCE_COVERED,
                          "per_prior": [{"id": "p1", "before": 0.4, "after": 0.7}, "odd"]}
    seen, stored = after["substrate_action_outcomes"], before["substrate_action_outcomes"]
    assert seen[1] == {**stored[1], "surprise_kind": marks.SOURCE_COVERED, **dict.fromkeys((
        "observed_after", "observed_delta", "predicted_delta", "prediction_error", "surprise_nats", "posterior_mean", "posterior_variance", "claim_upheld"))}
    events, told = after["temporal_self_event"], before["temporal_self_event"]
    ev = events["ao:1"]
    assert (ev["verdict"], ev["surprise_nats"], sorted(ev["payload_json"])) == (marks.SOURCE_COVERED, None, ["act_id", "dispatch_kind", "ended_at", "hidden"])
    assert runs["r2"] == was["r2"] and seen[2] == stored[2] and seen[3] == stored[3]
    assert {k: v for k, v in events.items() if k != "ao:1"} == {k: v for k, v in told.items() if k != "ao:1"}
    db.execute(marks.CLOSE_SQL, {"ids": [A_NOTE, run]})
    assert copies(db) == before


def test_the_run_of_a_concern_is_covered_with_it_everywhere_and_comes_back_with_it(db):
    """Prime's take-on and the run it started are acts of their own, and code marked them too."""
    for act_id, actor, ref in (("take", "prime", "intention:k1"), ("ran", "durable.intention", "durable_run:intention-k1"), ("stranger", "prime", "intention:k2")):
        db.execute("INSERT INTO public.grammar_acts (act_id, actor, verb, object_ref, outcome_value, outcome_note, opened_at) VALUES (%s,%s,'make',%s,1,'carried: it is stored',%s)",
                   (act_id, actor, ref, AT + timedelta(hours=1)))
        db.execute("INSERT INTO public.temporal_self_event (event_id, source_kind, source_ref, label, verdict, payload_json, surprise_nats) VALUES"
                   """ (%s, 'intention_close', %s, 'carried: it is stored', 'produced', '{"outcome_value": 1, "run_outcome": "completed", "surprise_nats": 0.1, "concern_id": "k"}', .1)""",
                   (f"ic:{act_id}", act_id))
    db.execute("UPDATE public.grammar_acts SET object_ref = 'prime_concern:k1' WHERE act_id = %s", (A_NOTE,))
    db.execute("GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly")
    db.execute(NEW)
    before, told = acts(db), copies(db)["temporal_self_event"]
    assert db.execute(COVER_RUN_LIVE_SQL).fetchone() == {"coalesce": False}      # the file of the day before is no cover of a run
    db.execute(RUN), db.execute(RUN)
    assert db.execute(COVER_RUN_LIVE_SQL).fetchone() == {"coalesce": True}       # what a repair asks before it puts this cover back
    assert copies(db)["temporal_self_event"] == told                # nothing open: the view reads as it did
    until = datetime.now(timezone.utc) + timedelta(hours=1)
    db.execute("UPDATE public.grammar_acts SET object_ref = 'later' WHERE act_id = 'ran'")
    db.execute(marks.OPEN_SQL, {"ids": [A_NOTE, A_MARK], "until": until})
    assert acts(db)["ran"]["outcome_note"] == "carried: it is stored"
    db.execute("UPDATE public.grammar_acts SET object_ref = 'durable_run:intention-k1' WHERE act_id = 'ran'")
    db.execute(marks.OPEN_SQL, {"ids": [A_NOTE], "until": until})     # again right before the answer: the run began after the day was drawn
    assert {r["act_id"] for r in db.execute("SELECT act_id FROM public.look_back_open").fetchall()} == {A_NOTE, A_MARK, "take", "ran"}
    seen, events = acts(db), copies(db)["temporal_self_event"]
    assert {i for i in seen if seen[i] != before[i]} == {A_NOTE, A_MARK, "take", "ran"} and seen["take"]["outcome_note"] == marks.NOTE_COVERED
    row_ = events["ic:take"]
    assert (row_["verdict"], row_["surprise_nats"], sorted(row_["payload_json"])) == (marks.SOURCE_COVERED, None, ["concern_id", "hidden"])
    assert "carried" not in str(row_) and events["ic:stranger"] == told["ic:stranger"]
    db.execute(marks.CLOSE_SQL, {"ids": [A_NOTE]})
    assert {r["act_id"] for r in db.execute("SELECT act_id FROM public.look_back_open").fetchall()} == {A_MARK}
    assert copies(db)["temporal_self_event"]["ic:take"] == told["ic:take"]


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
    for sql in ("SELECT * FROM public.grammar_acts", "SELECT * FROM public.act_downstream_use", "SELECT * FROM public.curiosity_run_outcomes",
                "DELETE FROM public.look_back_open RETURNING act_id"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            as_orion(db, sql)
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_durable_runs")
        db.execute(marks.OPEN_SQL, {"ids": [A_NOTE], "until": datetime.now(timezone.utc) + timedelta(hours=1)})
        assert db.execute(marks.IS_OPEN_SQL, {"id": A_NOTE}).fetchone()
    from orion.dig.look_back import COVERED_NOW_SQL
    assert list(as_orion(db, COVERED_NOW_SQL)) == [A_NOTE]                 # what dig look-back lists, by Orion's own login
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", as_orion(db, COVERED_NOW_SQL)[A_NOTE]["until"])
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_durable_runs")
        db.execute(marks.CLOSE_SQL, {"ids": [A_NOTE]})
    assert db.execute("SELECT count(*) AS n FROM public.look_back_open").fetchone()["n"] == 0


def test_the_door_for_read_grants_takes_the_file(db):
    """scripts/apply_orion_readonly_grant.py: it refuses a file that takes a read away whole, and undoes one that opens a blind column."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("the_door", ROOT / "scripts" / "apply_orion_readonly_grant.py")
    door = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(door)
    again = door.granted_after_revoke(NEW)
    assert [t for t in door._revoke_targets(NEW) if t not in again] == ["public.grammar_acts"]      # closed since 2026-12-11
    sql, refused = door.as_written_sql(NEW, [], "", ())
    assert not refused
    db.execute(sql)                                                # its last check runs inside, before COMMIT
    assert as_orion(db, "SELECT act_id FROM public.act_downstream_use") and as_orion(db, "SELECT run_id AS act_id FROM public.curiosity_run_outcomes")
    for hidden in ("used FROM public.act_downstream_use", "link_status FROM public.act_downstream_use",
                   "realized_nats FROM public.curiosity_run_outcomes", "per_prior FROM public.curiosity_run_outcomes"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            as_orion(db, "SELECT " + hidden)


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
            assert await marks.cover(pool, [A_NOTE], datetime.now(timezone.utc) + timedelta(hours=1))
            own = await app_main.act_by_id(A_NOTE)
            assert (own["outcome_source"], own["outcome_note"]) == (marks.SOURCE_COVERED, marks.NOTE_COVERED)
            await marks.uncover(pool, [A_NOTE])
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
    assert body.count(f"'{marks.NOTE_COVERED}'") == 1 and f"THEN '{marks.SOURCE_COVERED}' ELSE a.outcome_source" in body
    from orion.prime.found import IN_NOTE, LET_GO_PREFIX, NO_REASON
    drop = f"{LET_GO_PREFIX} "
    for piece in (f"'{marks.OWN_WORDS_FOLLOW}'", f"starts_with(a.outcome_note, '{drop}') THEN substr(a.outcome_note, {len(drop) + 1})",
                  f"strpos(a.outcome_note, '{IN_NOTE}') + {len(IN_NOTE)})", f"'{NO_REASON}'"):
        assert body.count(piece) == 1, piece


def catalog(db):
    """Every view, view comment, table, table grant and column grant that is about the seven names."""
    names = ("look_back_open", "act_downstream_use", "grammar_acts", "curiosity_run_outcomes", "substrate_action_outcomes", "temporal_self_event",
             "attention_loop_outcome")
    rows = db.execute("""SELECT n.nspname || '.' || c.relname AS name, c.relkind::text AS kind, c.reloptions, obj_description(c.oid) AS said,
        CASE WHEN c.relkind = 'v' THEN pg_get_viewdef(c.oid) END AS body, (SELECT array_agg(x::text ORDER BY x::text) FROM unnest(c.relacl) x) AS grants,
        (SELECT jsonb_object_agg(a.attname, a.attacl::text) FROM pg_attribute a WHERE a.attrelid = c.oid AND a.attacl IS NOT NULL) AS column_grants
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relname = ANY(%s) AND n.nspname IN ('public', 'orion_scope') AND c.relkind IN ('r', 'v')""", (list(names),)).fetchall()
    return {r.pop("name"): r for r in rows}


def test_the_undo_gives_back_every_old_view_comment_and_grant(db):
    db.execute("DROP VIEW orion_scope.substrate_action_outcomes, orion_scope.temporal_self_event")
    db.execute("CREATE TABLE IF NOT EXISTS public.attention_loop_outcome (id bigint, features_at_close jsonb)")
    loop = re.search(r"CREATE OR REPLACE VIEW orion_scope\.attention_loop.*?;\n", _COOLING, re.S).group(0)
    cooling = _COOLING.replace(loop, "CREATE OR REPLACE VIEW orion_scope.attention_loop_outcome AS SELECT * FROM public.attention_loop_outcome;\n")
    try:
        db.execute(OLD), db.execute(cooling)
        db.execute("GRANT SELECT ON orion_scope.grammar_acts, orion_scope.substrate_action_outcomes, orion_scope.temporal_self_event TO orion_hub")
        db.execute("GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly")          # as it is live
        before, rows, use_rows = catalog(db), acts(db), use(db)
        db.execute(NEW), db.execute(RUN)
        open_(db, A_NOTE, 30)
        assert catalog(db) != before and acts(db) != rows
        db.execute(OLD), db.execute(cooling)
        lines = [x.removeprefix("--undo ") for x in NEW.splitlines() if x.startswith("--undo ")]
        assert lines[0] == "BEGIN;" and lines[-1] == "COMMIT;"
        db.execute("\n".join(lines))
        after = catalog(db)
        assert after == before and "public.look_back_open" not in after
        assert acts(db) == rows and use(db) == use_rows                  # an act that was open is covered no more
        assert as_orion(db, "SELECT * FROM public.act_downstream_use") == use_rows          # the whole table again
        for name in re.findall(r"scripts/sql/[\w.-]+\.sql", NEW[NEW.index("-- Undo."):]):
            assert (ROOT / name).exists()
    finally:
        db.execute("DROP VIEW IF EXISTS orion_scope.attention_loop_outcome; DROP TABLE IF EXISTS public.attention_loop_outcome CASCADE")


def test_with_the_switch_off_the_lookup_covers_nothing_and_every_view_reads_as_stored(db, monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", DSN)
    from app import main as app_main

    before = acts(db)
    db.execute(NEW)
    open_(db, A_MARK, 30)

    async def scenario():
        async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False,
                                       kwargs={"autocommit": True, "row_factory": dict_row, "options": "-c search_path=public"}) as pool:
            monkeypatch.setattr(app_main, "_checkpointer_cm", pool)
            monkeypatch.setattr(app_main._settings, "look_back_enabled", True)
            assert (await app_main.act_by_id(A_MARK))["outcome_source"] == marks.SOURCE_COVERED
            monkeypatch.setattr(app_main._settings, "look_back_enabled", False)
            assert (await app_main.act_by_id(A_MARK))["outcome_value"] == 1.0
            assert acts(db)[A_MARK]["outcome_source"] == marks.SOURCE_COVERED          # the view, until the service starts
            assert await marks.uncover_all(pool)
            assert acts(db)[A_MARK] == before[A_MARK]
            db.execute("DROP TABLE public.look_back_open CASCADE")
            assert await marks.uncover_all(pool)                                          # after the undo: nothing to end, no error
    asyncio.run(scenario())
