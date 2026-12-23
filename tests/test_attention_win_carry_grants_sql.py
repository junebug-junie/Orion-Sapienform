"""Who can read and write what, on a real Postgres (acceptance checks 4 and 4b of
docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md): the offered-wins view and orion_letter_input.

Set CARRY_GRANTS_TEST_DSN to a disposable database's superuser DSN. Never the live one: the test drops the tables."""
from __future__ import annotations

import ast
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DSN = os.getenv("CARRY_GRANTS_TEST_DSN")
FILES = ("services/orion-sql-db/manual_migration_attention_win_offer_v1.sql",
         "services/orion-sql-db/manual_migration_orion_letter_input_v1.sql",
         "scripts/sql/2026-12-22_grant_services_attention_win_carry.sql",
         "scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql")
STORE = "services/orion-durable-runs/app/orion_day_store.py"
HUB_ORDER = "services/orion-hub/scripts/intention_order.py"
READABLE = ["correlation_id", "source", "ref", "about_ref", "tool_calls", "reply_text", "stored_at", "used_by_letter_date"]
VIEW_COLUMNS = ["win_id", "source", "won_at", "what_happened", "evidence_ref", "salience"]
INSERT = "INSERT INTO orion_letter_input (correlation_id, source, ref, reply_text) VALUES (%s, 'attention_win', 'intention:x', 'r')"


def sql_constant(rel: str, name: str) -> str:
    """A module-level SQL string, read without importing the service (Hub's module needs Hub's whole app)."""
    for node in ast.parse((REPO / rel).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            sql = ast.literal_eval(node.value)
            assert isinstance(sql, str) and sql.strip()
            return sql
    raise AssertionError(f"{name} is not a module-level string in {rel}")


def percent_style(sql: str) -> str:
    """Hub's driver writes $1, $2 ...; this test's driver writes %s. Only valid while each number is used once, in order."""
    numbers = [int(n) for n in re.findall(r"\$(\d+)", sql)]
    assert numbers == list(range(1, len(numbers) + 1)), numbers
    return re.sub(r"\$\d+", "%s", sql)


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


def test_orion_reads_the_named_columns_and_a_column_added_later_stays_closed(conn):
    cols = conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'orion_letter_input' "
                        "ORDER BY ordinal_position").fetchall()
    assert [c[0] for c in cols] == READABLE   # the grant names every column the migration makes
    conn.execute(INSERT, ("c1",))
    assert as_role(conn, "orion_readonly", f"SELECT {', '.join(READABLE)} FROM orion_letter_input")[0][0] == "c1"
    conn.execute("ALTER TABLE orion_letter_input ADD COLUMN later text")
    refused(conn, "orion_readonly", "SELECT later FROM orion_letter_input")
    refused(conn, "orion_readonly", "SELECT * FROM orion_letter_input")
    # A whole-table grant from an earlier copy of the file is taken back by the file as it is now.
    conn.execute("GRANT SELECT ON orion_letter_input TO orion_readonly")
    assert as_role(conn, "orion_readonly", "SELECT later FROM orion_letter_input") == [(None,)]
    conn.execute((REPO / FILES[3]).read_text())
    refused(conn, "orion_readonly", "SELECT later FROM orion_letter_input")
    assert as_role(conn, "orion_readonly", "SELECT correlation_id FROM orion_letter_input") == [("c1",)]


def test_the_statements_the_two_services_run_are_the_ones_their_roles_may_run(conn):
    """The static grant scan knows tables, not columns. This runs the services' own SQL as their roles, so a statement
    that starts to touch a column outside the grant fails here and not in the first live letter."""
    insert = percent_style(sql_constant(HUB_ORDER, "LETTER_INPUT_INSERT_SQL"))
    stored = percent_style(sql_constant(HUB_ORDER, "LETTER_INPUT_STORED_SQL"))
    read, mark = sql_constant(STORE, "LETTER_INPUTS_SQL"), sql_constant(STORE, "MARK_INPUTS_SQL")
    at = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    assert as_role(conn, "orion_hub", insert, "c1", "attention_win", "intention:x", "attention_win:w1", 3, "what I did", at) == 1
    # Orion can join their reply to the win it was about (review of PR #5758, question 3).
    assert as_role(conn, "orion_readonly", "SELECT ref, about_ref FROM orion_letter_input") == [("intention:x", "attention_win:w1")]
    assert as_role(conn, "orion_hub", stored, "c1") == [(3,)]
    rows = as_role(conn, "orion_durable_runs", read, at - timedelta(days=3), at + timedelta(hours=1), 5)
    assert [(r[0], r[3], r[4]) for r in rows] == [("c1", 3, "what I did")]
    assert as_role(conn, "orion_durable_runs", mark, date(2026, 12, 21), ["c1"]) == 1
    assert as_role(conn, "orion_durable_runs", read, at - timedelta(days=3), at + timedelta(hours=1), 5) == []
    # Each statement belongs to one service: the other role is refused it.
    refused(conn, "orion_hub", mark, date(2026, 12, 22), ["c1"])
    refused(conn, "orion_durable_runs", insert, "c2", "attention_win", "intention:x", "attention_win:w2", None, "r", at)


def test_hub_counts_the_tools_a_run_called_from_the_recorded_steps_of_its_turns(conn):
    """The step shapes are the live ones: a tool call is a block in an assistant message, and most steps have none."""
    from psycopg.types.json import Jsonb

    conn.execute("DROP TABLE IF EXISTS orion_turn_step")
    conn.execute((REPO / "services/orion-sql-db/manual_migration_orion_record_v1.sql").read_text())
    conn.execute("DROP TABLE IF EXISTS durable_resource_events")
    conn.execute("CREATE TABLE durable_resource_events (run_id text, event text, payload jsonb)")
    conn.execute("GRANT SELECT ON orion_turn_step, durable_resource_events TO orion_hub")   # as in the role file
    for run, turn in (("retried", "looked"), ("retried", "guessed"), ("once", "guessed")):
        conn.execute("INSERT INTO durable_resource_events VALUES (%s, 'run.started', %s)",
                     (run, Jsonb({"detail": {"step_correlation_id": turn}})))

    def tool(i, name):
        return {"type": "tool_use", "id": i, "name": name}
    for turn, contents in (("looked", [None, "text", [{"type": "text"}, tool("a", "Bash"), tool("b", "Read")], [tool("a", "Bash")],
                                       [{"type": "tool_result", "tool_use_id": "a"}]]),
                           ("guessed", [None, [{"type": "text"}], [tool("c", "ToolSearch")]])):
        for i, content in enumerate(contents):
            step = {"raw": {"message": {"content": content}} if content is not None else {"type": "system"}}
            conn.execute("INSERT INTO orion_turn_step (correlation_id, step_index, kind, summary, step, recorded_at) "
                         "VALUES (%s, %s, 'k', 's', %s, now())", (turn, i, Jsonb(step)))
    sql = percent_style(sql_constant(HUB_ORDER, "RUN_TOOLS_SQL"))
    # (turns, steps of the turn that wrote the reply, tool calls of the whole run)
    assert as_role(conn, "orion_hub", sql, "guessed", "once") == [(1, 3, 0)]
    assert as_role(conn, "orion_hub", sql, "guessed", "retried") == [(2, 3, 2)]   # the first try did the looking
    assert as_role(conn, "orion_hub", sql, "looked", "no such run") == [(1, 5, 2)]
    assert as_role(conn, "orion_hub", sql, "unknown", "no such run") == [(1, 0, 0)]
