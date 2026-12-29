"""Juniper's card answers and corrections never leave the house (design of 2026-12-29, acceptance check 8).

The Postgres test needs ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import os
import re
import sys
import time
import types
import uuid
from pathlib import Path

import pytest

from orion.memory import mesh_edge

REPO = Path(__file__).resolve().parents[3]
VIEW_SQL = REPO / "scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql"
MIGRATION = REPO / "services/orion-sql-db/manual_migration_juniper_guess_v1.sql"
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
ANSWER = "I keep the green kettle because it whistles in two notes at once."
FIRST = "No, the kettle stays because my sister painted the small handle red."
FIXED = "No, the kettle stays because the neighbour once fixed its lid for me."


def _fake(monkeypatch, cards):
    class Cur:
        rows: list = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, args=None):
            if sql == mesh_edge.CARD_WORDS_SQL:
                if isinstance(cards, Exception):
                    raise cards
                self.rows = cards
            else:
                self.rows = [{"text": "Quillon"}] if sql == mesh_edge.PERSON_NAMES_SQL else []

        def fetchall(self):
            return self.rows

    conn = types.SimpleNamespace(set_session=lambda **kw: None, cursor=lambda **kw: Cur(), close=lambda: None)
    extras = types.SimpleNamespace(RealDictCursor=object)
    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=lambda *a, **kw: conn, extras=extras))
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    return mesh_edge.load_guard("postgresql://x")


def test_a_public_write_that_quotes_a_card_answer_is_refused(monkeypatch):
    guard = _fake(monkeypatch, [{"source": "juniper_card:c1:answer", "text": ANSWER}])
    for text in (ANSWER, "Fix: she said the green kettle because it whistles in two notes at once, so we kept it."):
        with pytest.raises(mesh_edge.MeshEdgeLeak) as err:
            mesh_edge.check_outbound(text, surface="email", guard=guard)
        assert "kettle" not in str(err.value) and "juniper_card:c1:answer" in str(err.value)
    mesh_edge.check_outbound("Tidy the loader of the kettle page.", surface="email", guard=guard)


def test_no_guard_at_all_when_the_cards_cannot_be_read(monkeypatch):
    with pytest.raises(mesh_edge.MeshEdgeUnavailable):
        _fake(monkeypatch, PermissionError("permission denied for view juniper_card_words"))


def test_only_what_no_run_covers_is_marked_whole():
    link = "See https://example.org/kettle/one for the lid."
    runs = mesh_edge.runs_to_mark([ANSWER, "The tin one always stays shut.", "Too short to mark.", link])
    assert len(runs) == 6 + 1 + 1 and runs == sorted(runs) and mesh_edge.runs_to_mark(["Too short to mark."]) == []


def _finds(taken_back, text):
    marks = set(mesh_edge.runs_to_mark([taken_back]))
    guard = mesh_edge.MeshEdgeGuard(taken_back=mesh_edge.TakenBack(lambda ds: [i for i, d in enumerate(ds, 1) if d in marks]))
    return bool(guard.find(text))


def test_every_mark_is_six_to_eight_words_and_a_sentence_cut_up_by_a_link_still_has_one(monkeypatch):
    monkeypatch.setenv(mesh_edge.SHINGLE_WORDS_ENV_KEY, "5")      # what is stored does not follow the setting of the day
    link = "https://example.org/kettle/one/two/three/four"
    for said in (ANSWER, "The tin one always stays shut.", "The tin one always stays shut now.", "The tin one always stays shut for now.",
                 f"He said {link} was cruel {link} to me {link} and lied.", f"Read {link} privately then {link} sadly.",
                 f"I loved that small pot {link} and nobody else did.", f"She kept it near {link} for me."):
        assert _finds(said, f"Fix the cap. {said} Then the tests.") and not _finds(said, "Fix the cap of the kettle page, then run all of the tests.")
    # A mark of a link alone would hold every write that names it.
    assert mesh_edge.runs_to_mark([f"Look at {link} now."]) == []
    assert not _finds(f"She kept it near {link} for me.", f"See {link} for the page and more.")


@pytest.mark.parametrize("name, code, text, want", [
    ("UndefinedTable", "42P01", 'relation "orion_scope.juniper_card_words" does not exist', "the card-words view (orion_scope.juniper_card_words) is not in the database: apply scripts/sql/"),
    ("UndefinedTable", "42P01", 'relation "person" does not exist\nLINE 1: SELECT secret', "person is not in the database"),
    ("InsufficientPrivilege", "42501", "permission denied for view taken_back_match", "this login may not read taken_back_match: apply scripts/sql/"),
    ("InsufficientPrivilege", "42501", "permission denied for table person", "this login may not read person"),
    ("UndefinedColumn", "42703", "column secret", "another version than this code"),
    ("LockNotAvailable", "55P03", "canceling statement due to lock timeout", "was locked by other work for more than 2 seconds"),
    ("QueryCanceled", "57014", "canceling statement due to statement timeout", "took longer than 8 seconds"),
    ("OperationalError", None, "connection to server at secret failed", "did not answer or refused the connection"),
    ("AdminShutdown", "57P01", "terminating connection", "did not answer or refused the connection"),
    ("DataError", "22023", "secret", "the read failed (DataError)"),
    ("ModuleNotFoundError", None, "No module named psycopg2", "no Postgres driver"),
])
def test_each_way_a_read_fails_has_its_own_plain_reason_and_every_one_holds_the_write(monkeypatch, caplog, name, code, text, want):
    exc = ModuleNotFoundError(text) if name.startswith("Module") else type(name, (Exception,), {"pgcode": code})(text)
    with caplog.at_level("WARNING"), pytest.raises(mesh_edge.MeshEdgeUnavailable) as err:
        _fake(monkeypatch, exc)
    assert want in str(err.value) and want in caplog.text and f"err={name}" in caplog.text
    assert "secret" not in str(err.value) and "secret" not in caplog.text


def test_the_load_log_counts_the_card_words_and_holds_none(monkeypatch, caplog):
    caplog.set_level("INFO", logger=mesh_edge.logger.name)
    assert _fake(monkeypatch, [{"source": "juniper_card:c1:answer", "text": ANSWER}]).card_words == 1
    assert " card_words=1\n" in caplog.text and "kettle" not in caplog.text
    _fake(monkeypatch, [])       # a view that hides its rows is seen here, not refused: she may have answered nothing yet
    assert " card_words=0\n" in caplog.text


@pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
@pytest.mark.parametrize("locked", ["self_concept_history", "juniper_guess", "juniper_taken_back_mark", "juniper_taken_back_key"])
def test_a_locked_table_ends_the_load_in_seconds_and_nothing_leaves(monkeypatch, locked):
    """Without a limit the load waited for as long as the lock was held, and every writer with it."""
    psycopg2 = pytest.importorskip("psycopg2")
    name = f"meshlock_{uuid.uuid4().hex[:10]}"
    admin = psycopg2.connect(ADMIN_DSN)
    admin.autocommit = True
    cur = admin.cursor()
    for role in ("orion_readonly", "orion_hub"):
        cur.execute(f"DO $$ BEGIN CREATE ROLE {role} LOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    cur.execute(f'CREATE DATABASE "{name}"')
    dsn = ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}"
    db = psycopg2.connect(dsn)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    try:
        c = db.cursor()
        c.execute("CREATE TABLE orion_ask (ask_id text PRIMARY KEY, source_kind text, answer text, status text);"
                  "CREATE TABLE self_concept_history (concept_id text, content text);"
                  "CREATE TABLE episode_memory (memory_id text, statement text);"
                  "CREATE TABLE memory_crystallizations (crystallization_id text, summary text, kind text);"
                  "CREATE TABLE person (person_id text, display_name text, role text, status text);"
                  "CREATE TABLE person_fact (fact_id text, person_id text, category text, value_text text);"
                  "INSERT INTO person VALUES ('p1', 'Quillon', 'friend', 'active');"
                  "INSERT INTO orion_ask VALUES ('c1', 'curiosity_question', '" + ANSWER + "', 'answered')")
        c.execute(MIGRATION.read_text())
        db.commit()
        db.autocommit = True
        c.execute(VIEW_SQL.read_text())
        db.autocommit = False
        assert mesh_edge.load_guard(dsn, ttl_sec=0).card_words == 1     # the control: unlocked, it loads
        c.execute(f"LOCK TABLE {locked} IN ACCESS EXCLUSIVE MODE")
        started = time.monotonic()
        with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="was locked by other work for more than 2 seconds"):
            mesh_edge.load_guard(dsn, ttl_sec=0)
        assert time.monotonic() - started < 6
        with pytest.raises(mesh_edge.MeshEdgeUnavailable):
            monkeypatch.setattr(mesh_edge, "_cache", {})
            monkeypatch.setenv(mesh_edge.DSN_ENV_KEYS[0], dsn)
            mesh_edge.check_outbound("Anything at all, even harmless words.", surface="email")
        db.rollback()
    finally:
        db.close()
        cur.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()


def test_every_role_that_loads_the_filter_is_granted_the_view():
    import yaml

    services = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())["services"]
    body = "\n".join(l for l in VIEW_SQL.read_text().splitlines() if not l.lstrip().startswith("--"))
    for view in ("juniper_card_words", "taken_back_match"):
        granted = set(re.findall(rf"GRANT SELECT ON orion_scope\.{view} TO (\w+);", body))
        for name in ("orion-hub", "orion-harness-governor"):
            assert f"orion_scope.{view}" in services[name]["reads"]
            assert services[name]["current_role"] in granted
    assert "'curiosity_question', 'wonder_question'" in body
    assert "ORION-MIGRATION-REQUIRED-BY" not in VIEW_SQL.read_text() and "NEEDS JUNIPER'S YES" in VIEW_SQL.read_text()


@pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
def test_orions_own_login_reads_the_words_and_not_the_table():
    psycopg2 = pytest.importorskip("psycopg2")
    name = f"meshcards_{uuid.uuid4().hex[:10]}"
    admin = psycopg2.connect(ADMIN_DSN)
    admin.autocommit = True
    cur = admin.cursor()
    for role in ("orion_readonly", "orion_hub"):
        cur.execute(f"DO $$ BEGIN CREATE ROLE {role} LOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    cur.execute(f'CREATE DATABASE "{name}"')
    db = psycopg2.connect(ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}")
    db.autocommit = True
    try:
        c = db.cursor()
        c.execute("CREATE TABLE orion_ask (ask_id text PRIMARY KEY, source_kind text, answer text, answered_at timestamptz, status text)")
        c.execute(MIGRATION.read_text())
        c.execute(VIEW_SQL.read_text())
        c.execute(VIEW_SQL.read_text())      # idempotent
        c.execute("INSERT INTO orion_ask VALUES ('c1', 'curiosity_question', %s), ('w1', 'wonder_question', 'the blue one'), "
                  "('v1', 'vision_individual', 'a camera answer'), ('o1', 'curiosity_question', NULL)".replace("%s", "%(a)s"), {"a": ANSWER})
        c.execute("INSERT INTO juniper_guess (ask_id, guess, stranger_guess, left_is, correction, earlier_corrections) VALUES "
                  "('c1', 'You''ll say the lid.', 'You''ll say the tea.', 'orion', %s, %s)", (FIXED, [FIRST]))
        c.execute("SET ROLE orion_readonly")
        c.execute(mesh_edge.CARD_WORDS_SQL)
        assert sorted(c.fetchall()) == [("juniper_card:c1:answer", ANSWER), ("juniper_card:c1:correction", FIXED),
                                        ("juniper_card:c1:earlier_correction", FIRST),
                                        ("juniper_card:w1:answer", "the blue one")]
        c.execute("SELECT guess, stranger_guess FROM orion_scope.juniper_guess")
        assert c.fetchall() == [("You'll say the lid.", None)]
        c.execute("RESET ROLE")
        sealed = "SELECT sealed FROM orion_scope.juniper_guess"
        for change, want in (("UPDATE orion_ask SET status = 'open'", True), ("UPDATE orion_ask SET status = 'answered'", True),
                             ("UPDATE juniper_guess SET stranger_guess = NULL", False),    # nothing to tap
                             ("UPDATE orion_ask SET status = 'open'", True), ("UPDATE orion_ask SET status = 'expired'", True),
                             ("UPDATE juniper_guess SET stranger_guess = 'You''ll say the tea.'", True)):
            c.execute(change)
            c.execute(sealed)
            assert c.fetchall() == [(want,)], change
        c.execute("UPDATE orion_ask SET status = 'answered'")
        c.execute("SELECT col_description('orion_scope.juniper_guess'::regclass, attnum) FROM pg_attribute "
                  "WHERE attrelid = 'orion_scope.juniper_guess'::regclass AND attname = 'sealed'")
        assert "could still sway her" in c.fetchone()[0]
        c.execute("SET ROLE orion_readonly")
        for table in ("orion_ask", "juniper_guess"):
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                c.execute(f"SELECT * FROM public.{table}")
        c.execute("RESET ROLE")
        c.execute("UPDATE juniper_guess SET pick = 'orion', picked_at = now()")
        c.execute("SET ROLE orion_readonly")
        c.execute("SELECT * FROM orion_scope.juniper_guess")
        row = dict(zip([d.name for d in c.description], c.fetchone()))
        assert row["stranger_guess"] == "You'll say the tea." and "left_is" not in row and row["sealed"] is False
        c.execute("RESET ROLE")
        with pytest.raises(psycopg2.errors.DependentObjectsStillExist):   # why the rollback notes name an order
            c.execute("DROP TABLE juniper_guess")
        c.execute("DROP VIEW orion_scope.juniper_guess, orion_scope.juniper_card_words, orion_scope.taken_back_match")
        c.execute("DROP TABLE juniper_guess, juniper_taken_back_mark, juniper_taken_back_key")
    finally:
        db.close()
        cur.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()
