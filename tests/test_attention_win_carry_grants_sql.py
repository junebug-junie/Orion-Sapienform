"""Who can read and write what, on a real Postgres (acceptance checks 4 and 4b of
docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md): the offered-wins view and orion_letter_input.

Set CARRY_GRANTS_TEST_DSN to a disposable database's superuser DSN. Never the live one: the test drops the tables."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DSN = os.getenv("CARRY_GRANTS_TEST_DSN")
FILES = ("services/orion-sql-db/manual_migration_attention_win_offer_v1.sql",
         "services/orion-sql-db/manual_migration_orion_letter_input_v1.sql",
         "scripts/sql/2026-12-22_grant_services_attention_win_carry.sql",
         "scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql")
VIEW_COLUMNS = ["win_id", "source", "won_at", "what_happened", "evidence_ref", "salience"]
INSERT = "INSERT INTO orion_letter_input (correlation_id, source, ref, reply_text) VALUES (%s, 'attention_win', 'intention:x', 'r')"


def test_the_view_is_not_in_orion_scope_and_shows_nothing_of_the_test():
    """orion_scope is the schema orion_readonly reads first; the blind gate fails on a view there they cannot select."""
    body = (REPO / FILES[2]).read_text()
    code = "\n".join(line.split("--", 1)[0] for line in body.splitlines())
    assert "VIEW public.attention_win_offered" in code and "orion_scope" not in code
    assert "GRANT SELECT ON public.attention_win_offer " not in code


@pytest.fixture
def conn():
    if not DSN:
        pytest.skip("CARRY_GRANTS_TEST_DSN required")
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute("DROP VIEW IF EXISTS attention_win_offered")
        c.execute("DROP TABLE IF EXISTS attention_win_offer, orion_letter_input")
        for role in ("orion_hub", "orion_durable_runs", "orion_readonly"):
            if c.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is None:
                c.execute(f"CREATE ROLE {role}")
            c.execute(f"GRANT USAGE ON SCHEMA public TO {role}")
        for _ in range(2):   # every file can run again
            for f in FILES:
                c.execute((REPO / f).read_text())
        yield c


def as_role(conn, role, sql, *args):
    conn.execute(f"SET ROLE {role}")
    try:
        cur = conn.execute(sql, args or None)
        return cur.fetchall() if cur.description else cur.rowcount
    finally:
        conn.execute("RESET ROLE")


def refused(conn, role, sql, *args):
    from psycopg.errors import InsufficientPrivilege

    with pytest.raises(InsufficientPrivilege):
        as_role(conn, role, sql, *args)


def test_hub_sees_offered_wins_only_and_orion_sees_neither(conn):
    for wid, counted, arm, proof in (("offered", True, "offered", False), ("held", True, "held_back", False),
                                     ("proof", False, None, True), ("uncounted", False, None, False)):
        conn.execute("INSERT INTO attention_win_offer (win_id, test_id, source, first_row_at, won_at, counted, arm, proof) "
                     "VALUES (%s, 't', 's', now(), now(), %s, %s, %s)", (wid, counted, arm, proof))
    assert {r[0] for r in as_role(conn, "orion_hub", "SELECT win_id FROM attention_win_offered")} == {"offered", "proof"}
    cols = conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'attention_win_offered' "
                        "ORDER BY ordinal_position").fetchall()
    assert [c[0] for c in cols] == VIEW_COLUMNS
    refused(conn, "orion_hub", "SELECT 1 FROM attention_win_offer")
    for rel in ("attention_win_offer", "attention_win_offered"):
        refused(conn, "orion_readonly", f"SELECT 1 FROM {rel}")


def test_each_role_can_do_its_part_with_the_letter_inputs_and_no_more(conn):
    assert as_role(conn, "orion_hub", INSERT, "c1") == 1
    assert as_role(conn, "orion_hub", INSERT + " ON CONFLICT (correlation_id) DO NOTHING", "c1") == 0
    assert as_role(conn, "orion_hub", "SELECT correlation_id FROM orion_letter_input") == [("c1",)]
    mark = "UPDATE orion_letter_input SET used_by_letter_date = '2026-12-21' WHERE correlation_id = 'c1'"
    refused(conn, "orion_hub", mark)
    assert as_role(conn, "orion_durable_runs", mark) == 1
    refused(conn, "orion_durable_runs", "UPDATE orion_letter_input SET reply_text = 'other'")
    refused(conn, "orion_durable_runs", INSERT, "c2")
    assert as_role(conn, "orion_readonly", "SELECT used_by_letter_date::text FROM orion_letter_input") == [("2026-12-21",)]
    refused(conn, "orion_readonly", INSERT, "c3")
    refused(conn, "orion_readonly", mark)
