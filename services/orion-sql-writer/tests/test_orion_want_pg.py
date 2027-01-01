"""Orion's wants against a real Postgres (issue #4693, Orion review round 2): the real migration (twice), the real
sql-writer model and row builder, and dig's real head / count SQL. Skipped without ORION_TEST_PG_URI (a throwaway
database: the test creates and drops its own schema). CI: .github/workflows/orion-sql-writer-tests.yml."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services" / "orion-sql-db" / "manual_migration_orion_want_v1.sql"
LIFE = MIGRATION.with_name("manual_migration_orion_want_life_v1.sql")
ROLLBACK = MIGRATION.with_name("manual_migration_orion_want_life_v1_rollback.sql")
SEATS = MIGRATION.with_name("manual_migration_way_round_seats_v1.sql")
NEED = MIGRATION.with_name("manual_migration_orion_need_reach_v1.sql")
NEED_ROLLBACK = MIGRATION.with_name("manual_migration_orion_need_reach_v1_rollback.sql")
# What dig reads beside them: a want's pursuits, what Prime was shown, the rises that made no offer, and with-you asks.
READ_TOO = [MIGRATION.with_name(f"manual_migration_{n}.sql") for n in ("orion_pursuit_v1", "prime_thought_attention_v1", "prime_thought_attention_wants_v1", "orion_need_refusal_v1", "orion_with_you_v1")]
GRANT = REPO / "scripts" / "sql" / "2026-12-24_grant_orion_readonly_orion_want_life.sql"
T = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
# The tables dig's reads join (only the columns they read).
JOINED = ("CREATE TABLE chat_history_log (correlation_id text, session_id text, created_at timestamp, prompt text, "
          "response text, reply_turn_id text)",
          "CREATE TABLE harness_turn_trace (correlation_id text, workflow text, created_at timestamp)")


def _ev(**kw):
    from orion.schemas.orion_want import OrionWantEventV1

    base = {"want_id": "want_aaaaaaaaaaaa", "because": "why", "turn_corr": "turn-1"}
    return OrionWantEventV1(**{**base, **kw})


def test_the_real_ddl_stamps_each_row_and_one_change_settles_a_race():
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.orm import Session

    from app.models.orion_want import OrionWantEventSQL, orion_want_event_row
    from orion.dig import wants as W

    schema = "orion_want_test_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as c:
            c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
            c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))  # twice: changes nothing
            c.exec_driver_sql("CREATE TABLE orion_project (project_id text)")
        _run(engine, LIFE)  # the writer's model has its columns
        _run(engine, NEED)
        with engine.begin() as c:
            for ddl in JOINED:
                c.exec_driver_sql(ddl)

        spoke = _ev(action="spoke", words="a quiet hour", status="active", at=T)
        # Two turns answer the spoke at once: the drop's turn clock reads LATER, the change's earlier.
        drop = _ev(action="dropped", words="a quiet hour", status="dropped", at=T + timedelta(minutes=9),
                   supersedes_event_id=spoke.event_id)
        change = _ev(action="changed", words="a quiet hour, outside", status="active", at=T + timedelta(minutes=1),
                     supersedes_event_id=spoke.event_id)
        # ONE transaction for all three (the hard case for a now() default): the writer path, the model's own row.
        with Session(engine) as s:
            for ev in (spoke, drop, change):
                s.add(OrionWantEventSQL(**orion_want_event_row(ev)))
                s.flush()
                s.execute(sqlalchemy.text("SELECT pg_sleep(0.002)"))
            s.commit()

        def q(sql):
            with engine.connect() as c:
                return [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in c.exec_driver_sql(sql)]

        stamps = [r["stored_at"] for r in q(
            "SELECT row_to_json(t) FROM (SELECT event_id, stored_at FROM orion_want_event ORDER BY stored_at) t")]
        assert len(set(stamps)) == 3  # clock_timestamp(): per row, not the transaction's start
        (head,) = q(W.head_sql("want_aaaaaaaaaaaa"))
        assert head["event_id"] == drop.event_id and head["n_heads"] == 2  # a drop wins a race
        assert [o["event_id"] for o in head["other_heads"]] == [change.event_id]
        with engine.connect() as c:
            counts = c.exec_driver_sql(W.active_counts_sql()).mappings().one()
        assert (counts["active"], counts["raced"]) == (0, 1)

        # One change settles it: it supersedes the shown head and also the other head.
        settle = _ev(action="changed", words="a quiet hour, at dusk", status="active", at=T + timedelta(minutes=20),
                     supersedes_event_id=drop.event_id, also_supersedes=[change.event_id])
        with Session(engine) as s:
            s.add(OrionWantEventSQL(**orion_want_event_row(settle)))
            s.commit()
        (head,) = q(W.head_sql("want_aaaaaaaaaaaa"))
        assert head["event_id"] == settle.event_id and head["n_heads"] == 1 and head["other_heads"] == []
        assert head["also_supersedes"] == [change.event_id]
        with engine.connect() as c:
            counts = c.exec_driver_sql(W.active_counts_sql()).mappings().one()
        assert (counts["active"], counts["raced"]) == (1, 0)
        events = q(W.show_sql("want_aaaaaaaaaaaa"))
        assert len(events) == 4  # every version stays in the history
        (w,) = W.fold_wants(events)  # the fold over the real rows agrees with the SQL head
        assert w["current"]["event_id"] == settle.event_id and w["heads"] == 1
        (row,) = q(W.list_sql())
        assert row["want_id"] == "want_aaaaaaaaaaaa" and row["n_heads"] == 1

        # A change-vs-change race in one transaction: no drop to win, so the store clock decides. The turn clocks
        # (at) read the other way round; the head must be the change stored last.
        b0 = _ev(want_id="want_bbbbbbbbbbbb", action="spoke", words="b", status="active", at=T)
        first = _ev(want_id="want_bbbbbbbbbbbb", action="changed", words="b, first stored", status="active",
                    at=T + timedelta(minutes=9), supersedes_event_id=b0.event_id)
        last = _ev(want_id="want_bbbbbbbbbbbb", action="changed", words="b, last stored", status="active",
                   at=T + timedelta(minutes=1), supersedes_event_id=b0.event_id)
        with Session(engine) as s:
            for ev in (b0, first, last):
                s.add(OrionWantEventSQL(**orion_want_event_row(ev)))
                s.flush()
                s.execute(sqlalchemy.text("SELECT pg_sleep(0.002)"))
            s.commit()
        (head,) = q(W.head_sql("want_bbbbbbbbbbbb"))
        assert head["event_id"] == last.event_id and head["n_heads"] == 2
        (w,) = W.fold_wants(q(W.show_sql("want_bbbbbbbbbbbb")))
        assert w["current"]["event_id"] == last.event_id and w["heads"] == 2
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()


def _run(engine, path):
    """As psql runs the file: its own BEGIN and COMMIT, statement by statement on one connection."""
    raw = engine.raw_connection()
    conn = raw.driver_connection
    conn.autocommit = True
    try:
        with conn.cursor() as c:
            c.execute(path.read_text(encoding="utf-8"))
    except Exception:
        with conn.cursor() as c:
            c.execute("ROLLBACK")
        raise
    finally:
        conn.autocommit = False
        raw.close()


def test_the_life_of_a_want_on_the_real_ddl():
    """Rows written before the migration survive it, every new act is stored by the writer's own path, and dig's real SQL
    reads them: heads, counts, held, refs, and the life of one want."""
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    from app.models.orion_want import (
        OrionWantEventSQL, OrionWantTouchMarkSQL, orion_want_event_row, orion_want_touch_mark_row,
    )
    from orion.dig import wants as W
    from orion.schemas.orion_want import OrionWantEventV1, OrionWantTouchMarkV1

    schema = "orion_want_life_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})

    def q(sql):
        with engine.connect() as c:
            return [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in c.exec_driver_sql(sql.replace("%", "%%"))]

    class Runner:  # dig's reader, on the real database
        def run(self, sql, flags):
            return "".join(json.dumps(r) + "\n" for r in q(sql)), 0

    def write(ev):
        with Session(engine) as s:
            s.add(OrionWantEventSQL(**orion_want_event_row(ev)) if isinstance(ev, OrionWantEventV1)
                  else OrionWantTouchMarkSQL(**orion_want_touch_mark_row(ev)))
            s.commit()

    wid = "want_aaaaaaaaaaaa"
    try:
        _run(engine, MIGRATION)
        with pytest.raises(W.WantError, match="events.about.*held.*trying"):
            W.require_life(Runner(), "events")
        with pytest.raises(W.WantError, match="marks.record_ref, marks.touch_id, marks.want_id"):
            W.require_life(Runner(), "marks")
        with engine.begin() as c:
            for ddl in (*JOINED,
                        "CREATE TABLE orion_project (project_id text, title text, status text, opened_at timestamptz)",
                        "CREATE TABLE grammar_acts (act_id text, actor text, verb text, object_ref text, goal_ref text, "
                        "opened_at timestamptz, closed_at timestamptz, outcome_value float8, outcome_note text)",
                        "CREATE TABLE episode_memory (memory_id int, episode_id text, occurred_at timestamptz, created_at timestamptz)",
                        "CREATE TABLE episode_memory_referent (memory_id int, referent_key text, node_id text)",
                        "CREATE TABLE temporal_self_event (event_id text, subject_ref text, occurred_at timestamptz)"):
                c.exec_driver_sql(ddl)
            c.exec_driver_sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at) "
                              "VALUES ('wantev_000000000001', %s, 'spoke', 'a town', 'why', 'active', %s)", (wid, T))
            c.exec_driver_sql("INSERT INTO episode_memory VALUES (1, 'e1', now(), now()), (2, 'e1', now(), now()), (3, 'e2', now(), now())")
            c.exec_driver_sql("INSERT INTO episode_memory_referent VALUES (1, 'project:town', 'n1'), (2, 'project:town', 'n1'), "
                              "(3, 'project:town', 'n1'), (3, 'person:juniper', 'n2'), (3, 'project:town-hall', NULL)")
            c.exec_driver_sql("INSERT INTO temporal_self_event VALUES ('x', 'place:town-square', now()), ('y', 'town-run-1', now())")
        # The show SQL works before the migration too: dig may be ahead of the database.
        assert q(W.show_sql(wid))[0]["about"] is None
        for _ in range(2):  # twice: changes nothing
            _run(engine, LIFE)
        with pytest.raises(W.WantError, match="needs.from_need, needs.serves.*orion_need_reach_v1"):
            W.require_life(Runner(), "needs")
        assert q(W.show_sql(wid))[0]["serves"] is None  # dig may be ahead of this one too
        for _ in range(2):
            for path in (NEED, *READ_TOO):
                _run(engine, path)
        with pytest.raises(W.WantError, match="seats.about_ref.*way_round_seats_v1"):
            W.require_life(Runner(), "seats")
        with engine.begin() as c:
            c.exec_driver_sql("CREATE TABLE experience_shown (shown_id text)")
        for _ in range(2):  # before the writer that names the column in every mark
            _run(engine, SEATS)
        W.require_life(Runner(), "marks", "seats")
        (old,) = q(W.show_sql(wid))
        assert old["about"] == [] and old["wait_for"] is None and old["words"] == "a town"

        # What a turn's commands store, through the schema and the writer's row builder. An older event has no about.
        older = {k: v for k, v in _ev(want_id="want_bbbbbbbbbbbb", action="spoke", words="b", status="active",
                                      at=T).model_dump(mode="json").items() if k not in ("about", "wait_for", "expect", "serves", "from_need")}
        write(OrionWantEventV1.model_validate(older))
        head = "wantev_000000000001"
        for i, (action, status, extra) in enumerate([
                ("held", "active", {"about": ["project:town", "person:unknown"]}),
                ("waiting", "active", {"wait_for": "juniper_chat"}),
                ("trying", "active", {"expect": "two streets"})]):
            ev = _ev(action=action, words="a town", status=status, at=T + timedelta(minutes=i + 1),
                     supersedes_event_id=head, **extra)
            write(ev)
            head = ev.event_id
        W.require_life(Runner(), "events", "marks", "projects")  # ready: the columns, and the CHECK by its real text
        assert W.open_try(q(W.show_sql(wid)))["expect"] == "two streets"
        (held,) = W.held_wants(q(W.held_events_sql()))
        assert (held.want_id, held.about, held.wait_for) == (wid, ("project:town", "person:unknown"), "juniper_chat")

        # Refs: a resolved referent or a subject with a kind; conversations are counted once; Juniper is never offered.
        assert {(r["ref"], r["source"], r["n"]) for r in q(W.refs_sql(["town"]))} == {
            ("project:town", "memories", 2), ("place:town-square", "diary", 1)}
        assert q(W.refs_sql(["town", "square"]))[0]["ref"] == "place:town-square"
        assert q(W.refs_sql(["juniper"])) == []
        assert {r["ref"] for r in q(W.known_refs_sql(["project:town", "place:town-square", "project:town-hall", "project:x"]))} == {
            "project:town", "place:town-square"}

        with engine.begin() as c:
            c.exec_driver_sql("INSERT INTO orion_want_touch (touch_id, want_id, record_ref, anchor_ref, kind, label, touched_at) VALUES "
                              "('wanttouch_00000000000a', %s, 'episode:e1', 'project:town', 'conversation', 'a talk', now())", (wid,))
            c.exec_driver_sql("INSERT INTO orion_want_offer VALUES ('wantoffer_00000000000a', %s, 'touch', "
                              "'{wanttouch_00000000000a}', 'a town: a talk', now())", (wid,))
            c.exec_driver_sql("INSERT INTO grammar_acts VALUES ('a1', 'prime', 'carry', 'x', %s, now(), NULL, NULL, NULL)", ("want:" + wid,))
            c.exec_driver_sql("INSERT INTO orion_project (project_id, title, status, opened_at, from_want_id) "
                              "VALUES ('proj_1', 'My town', 'active', now(), %s)", (wid,))
        for minute, about in ((1, True), (2, False)):
            write(OrionWantTouchMarkV1(touch_id="wanttouch_00000000000a", about_this=about, at=T + timedelta(minutes=minute), turn_corr="t"))
        # A link: only to a stored record, read back before and after its touch row exists, and marked like any touch.
        assert q(W.record_sql("act:a1")) and q(W.record_sql("episode:e1")) and not q(W.record_sql("act:zz"))
        for ref in ("camera:on", "camera:on:at:2026-12-24"):
            assert not q(W.record_sql(ref))
        with engine.begin() as c:
            c.exec_driver_sql("INSERT INTO temporal_self_event VALUES ('camera:on', 'x:y', now())")
        assert q(W.record_sql("camera:on")) and q(W.record_sql("camera:on:at:2026-12-24"))
        touch = W.touch_id_for(wid, "act:a1")
        write(OrionWantTouchMarkV1(touch_id=touch, about_this=True, want_id=wid, record_ref="act:a1", at=T, turn_corr="t"))
        write(OrionWantTouchMarkV1(touch_id=touch, about_this=False, at=T, turn_corr="t"))
        assert q(W.linked_sql(touch))[0]["want_id"] == wid
        assert [m["touch_id"] for m in q(W.life_sql(wid)["marks"])].count(touch) == 2
        assert q(W.life_sql("want_bbbbbbbbbbbb")["marks"]) == []
        seat = W.cmd_seat("prior:self:a:b", "act:a1", False, Runner(), publish=write, turn_corr="t", sleep=lambda _s: None)[1]
        assert q("SELECT row_to_json(m) FROM orion_want_touch_mark m WHERE about_ref IS NOT NULL")[0]["touch_id"] == seat["touch_id"]
        lines, full = W.cmd_show(wid, Runner(), now=datetime.now(timezone.utc))
        text = "\n".join(lines)
        assert full["unread"] == {} and [len(full[k]) for k in ("touches", "marks", "offers", "acts", "projects")] == [1, 4, 1, 1, 1]
        assert "linked: by Orion to [act:a1] (marked since: NOT about this want)" in text and "OPEN TRY" in text
        assert "NOT about this want" in text and 'proj_1 "My town"' in text and " tried: prime carry x (act:a1)" in text
        # The same record touches a want once; a reason outside the two is refused.
        for bad in ("INSERT INTO orion_want_touch (touch_id, want_id, record_ref, anchor_ref, kind, touched_at) "
                    f"VALUES ('wanttouch_00000000000b', '{wid}', 'episode:e1', 'x:y', 'k', now())",
                    f"INSERT INTO orion_want_offer VALUES ('wantoffer_b', '{wid}', 'mood', '{{}}', '', now())"):
            with pytest.raises(IntegrityError), engine.begin() as c:
                c.exec_driver_sql(bad)

        # Met: out of the active list, the counts and the same-want check; still found by its words.
        write(_ev(action="met", words="a town", status="met", at=T + timedelta(minutes=5), supersedes_event_id=head))
        assert [r["want_id"] for r in q(W.list_sql())] == ["want_bbbbbbbbbbbb"] == [r["want_id"] for r in q(W.active_sql())]
        assert [(r["want_id"], r["status"]) for r in q(W.list_sql(["town"]))] == [(wid, "met")]
        with engine.connect() as c:
            assert c.exec_driver_sql(W.active_counts_sql()).mappings().one()["active"] == 1
        assert W.held_wants(q(W.held_events_sql())) == []

        # The rollback refuses, whole, while a held or met event exists; without them it restores the first rules.
        with pytest.raises(Exception, match="orion_want_event_action_ck"):
            _run(engine, ROLLBACK)
        assert len(q("SELECT row_to_json(t) FROM orion_want_touch t")) == 1
        with engine.begin() as c:
            c.exec_driver_sql("DELETE FROM orion_want_event WHERE action IN ('held', 'waiting', 'trying', 'met')")
        _run(engine, ROLLBACK)
        assert "about" not in q("SELECT row_to_json(e) FROM orion_want_event e")[0]
        with pytest.raises(IntegrityError), engine.begin() as c:
            c.exec_driver_sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at) "
                              f"VALUES ('wantev_x', '{wid}', 'met', 'w', 'b', 'met', now())")
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()


def test_the_read_grant_names_every_column_of_the_tables_of_a_wants_life():
    """Named columns only. Compared with the real tables after every migration that names one of them, so a column that a later
    migration adds and no grant file names is seen here, not lost to Orion without a word."""
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    import re

    tables = ("orion_want_touch", "orion_want_touch_mark", "orion_want_offer", "orion_need_reach", "orion_need_refusal")
    named = re.compile(r"\b(?:" + "|".join(tables) + r")\b")
    later = [p for p in sorted(LIFE.parent.glob("manual_migration_*.sql"))
             if p != LIFE and not p.stem.endswith("_rollback") and named.search(p.read_text(encoding="utf-8"))]
    granted: dict = {}
    for path in sorted(GRANT.parent.glob("*_grant_orion_readonly_*.sql")):
        for cols, t in re.findall(r"GRANT SELECT \(([^)]*)\)\s+ON public\.(\w+) TO orion_readonly;", path.read_text(encoding="utf-8")):
            if t in tables:
                granted.setdefault(t, set()).update(c.strip() for c in cols.split(","))
    schema = "orion_want_grant_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    try:
        _run(engine, MIGRATION)
        with engine.begin() as c:
            c.exec_driver_sql("CREATE TABLE orion_project (project_id text)")
            c.exec_driver_sql("CREATE TABLE experience_shown (shown_id text)")
        for path in (LIFE, *later):
            _run(engine, path)
        with engine.connect() as c:
            real: dict = {}
            for table, column in c.exec_driver_sql("SELECT table_name, column_name FROM information_schema.columns "
                                                   f"WHERE table_schema = '{schema}'"):
                real.setdefault(table, set()).add(column)
        assert granted == {t: real[t] for t in tables}
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()


def test_a_need_that_reached_for_a_want_on_the_real_ddl():
    """Without the life migration first: this one needs nothing it makes. A want said for an open need, one a need brought, and one for
    no need are stored by the writer's own path, and dig's real SQL reads each back to its need."""
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    from app.models.orion_want import OrionWantEventSQL, orion_want_event_row
    from orion.dig import wants as W
    from orion.schemas.orion_want import need_reach_id

    schema = "orion_need_reach_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})

    class Runner:
        def run(self, sql, flags):
            with engine.connect() as c:
                rows = [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in c.exec_driver_sql(sql.replace("%", "%%"))]
            return "".join(json.dumps(r) + "\n" for r in rows), 0

    def write(ev):
        with Session(engine) as s:
            s.add(OrionWantEventSQL(**orion_want_event_row(ev)))
            s.commit()

    def do(*args, at=T):
        return W.run_want(list(args), Runner(), publish=write, turn_corr="turn-1", now=at, sleep=lambda _s: None)

    try:
        _run(engine, MIGRATION)
        for path in (NEED, LIFE, NEED):  # this one first, as when both land in one merge
            if path == LIFE:
                with engine.begin() as c:
                    c.exec_driver_sql("CREATE TABLE orion_project (project_id text, title text, status text, opened_at timestamptz)")
            _run(engine, path)
        for path in READ_TOO:
            _run(engine, path)
        with engine.begin() as c:
            for ddl in (*JOINED, "CREATE TABLE grammar_acts (act_id text, actor text, verb text, object_ref text, goal_ref text, "
                                 "opened_at timestamptz, closed_at timestamptz, outcome_value float8, outcome_note text)"):
                c.exec_driver_sql(ddl)
        plain = do("a quiet hour", "--because", "rest")[2]["want_id"]
        open_need, brought = need_reach_id("connection", "s:1"), need_reach_id("connection", "s:2", plain)
        add = ("INSERT INTO orion_need_reach (reach_id, need, need_ref, line, want_id, reached_at) VALUES (%s, %s, %s, 'a longer quiet', %s, %s)")
        with engine.begin() as c:
            c.exec_driver_sql(add, (open_need, "connection", "s:1", None, T - timedelta(minutes=5)))
            c.exec_driver_sql(add, (brought, "connection", "s:2", plain, T + timedelta(hours=1)))
        born = do("a longer talk", "--because", "it is quiet", "--for", "connection,learning", "--from-need", open_need)[2]["want_id"]
        do("hold", plain, "--because", "I carry it", "--for", "connection", at=T + timedelta(minutes=1))
        with pytest.raises(W.WantError, match="was not an open need"):
            do("another", "--because", "x", "--from-need", brought)
        with engine.begin() as c:
            c.exec_driver_sql("UPDATE orion_need_reach SET quiet_at = %s WHERE reach_id = %s", (T + timedelta(hours=2), brought))
            c.exec_driver_sql("INSERT INTO orion_project VALUES ('proj_1', 'A letter', 'active', %s, %s)", (T + timedelta(hours=1), born))

        lines, full = W.cmd_show(born, Runner(), now=T + timedelta(hours=3))
        assert full["unread"] == {} and [r["reach_id"] for r in full["reaches"]] == [open_need]
        assert lines[0].startswith("It began as: the need connection (2026-12-09 14:55Z)")
        assert any('goal: the project "A letter"' in x for x in lines)
        lines, full = W.cmd_show(plain, Runner(), now=T + timedelta(hours=3))
        assert [r["reach_id"] for r in full["reaches"]] == [brought] and lines[0].startswith("It began as: a want said")
        assert any("the need was seen to be quiet 2026-12-09 17:00Z" in x for x in lines)
        got = W.cmd_list(["--for", "connection"], Runner(), now=T)[1]["wants"]
        assert [(w["want_id"], w["held"]) for w in got] == [(plain, True), (born, False)]
        assert [w["want_id"] for w in W.cmd_list(["--for", "learning"], Runner(), now=T)[1]["wants"]] == [born]
        assert W.cmd_list(["--for", "surprise"], Runner(), now=T)[1]["wants"] == []

        for bad in ((open_need, "connection", "s:1", None, T), ("needreach_x", "horizon", "s:9", None, T)):  # one rise once; three needs
            with pytest.raises(IntegrityError), engine.begin() as c:
                c.exec_driver_sql(add, bad)

        # The rollback takes away only what this added.
        _run(engine, NEED_ROLLBACK)
        with engine.connect() as c:
            assert c.exec_driver_sql("SELECT count(*) FROM orion_want_event").scalar() == 3
            assert c.exec_driver_sql("SELECT to_regclass('orion_need_reach')").scalar() is None
        with pytest.raises(W.WantError, match="needs.serves"):
            W.require_life(Runner(), "needs")
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()
