"""Juniper's card answers and corrections never leave the house (design of 2026-12-29, acceptance check 8).

The Postgres test needs ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import os
import re
import sys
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
FIXED = "No, the kettle stays because the neighbour once fixed its lid for me."


def _fake(monkeypatch, cards):
    class Cur:
        rows: list = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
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


def test_every_role_that_loads_the_filter_is_granted_the_view():
    import yaml

    services = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())["services"]
    body = "\n".join(l for l in VIEW_SQL.read_text().splitlines() if not l.lstrip().startswith("--"))
    granted = set(re.findall(r"GRANT SELECT ON orion_scope\.juniper_card_words TO (\w+);", body))
    for name in ("orion-hub", "orion-harness-governor"):
        assert "orion_scope.juniper_card_words" in services[name]["reads"]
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
        c.execute("CREATE TABLE orion_ask (ask_id text PRIMARY KEY, source_kind text, answer text, answered_at timestamptz)")
        c.execute(MIGRATION.read_text())
        c.execute(VIEW_SQL.read_text())
        c.execute(VIEW_SQL.read_text())      # idempotent
        c.execute("INSERT INTO orion_ask VALUES ('c1', 'curiosity_question', %s), ('w1', 'wonder_question', 'the blue one'), "
                  "('v1', 'vision_individual', 'a camera answer'), ('o1', 'curiosity_question', NULL)".replace("%s", "%(a)s"), {"a": ANSWER})
        c.execute("INSERT INTO juniper_guess (ask_id, guess, stranger_guess, left_is, correction) VALUES "
                  "('c1', 'You''ll say the lid.', 'You''ll say the tea.', 'orion', %s)", (FIXED,))
        c.execute("SET ROLE orion_readonly")
        c.execute(mesh_edge.CARD_WORDS_SQL)
        assert sorted(c.fetchall()) == [("juniper_card:c1:answer", ANSWER), ("juniper_card:c1:correction", FIXED),
                                        ("juniper_card:w1:answer", "the blue one")]
        c.execute("SELECT guess, stranger_guess FROM orion_scope.juniper_guess")
        assert c.fetchall() == [("You'll say the lid.", None)]
        for table in ("orion_ask", "juniper_guess"):
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                c.execute(f"SELECT * FROM public.{table}")
        c.execute("RESET ROLE")
        c.execute("UPDATE juniper_guess SET pick = 'orion', picked_at = now()")
        c.execute("SET ROLE orion_readonly")
        c.execute("SELECT * FROM orion_scope.juniper_guess")
        row = dict(zip([d.name for d in c.description], c.fetchone()))
        assert row["stranger_guess"] == "You'll say the tea." and "left_is" not in row
    finally:
        db.close()
        cur.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()
