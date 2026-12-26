"""`dig play`'s own SQL against a REAL Postgres, as orion_readonly, with only the grant file applied (PR #5977).

The unit tests answer each read from a fixture, so they would stay green on SQL that does not parse, names a closed
column, or misreads a stored shadow. Here the table comes from its two migrations, the rows have the shape
orion-prediction stores, and the grant is the file itself.

Database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI: orion-readonly-blind-guard.yml), else a throwaway local cluster, else
skipped. Never the live database.
"""
from __future__ import annotations

import importlib.util
import io
import json
import uuid
from datetime import datetime
from pathlib import Path

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from orion.body_atlas.sources import psql_rows  # noqa: E402
from orion.dig import play  # noqa: E402
from tests.test_blind_experiment_arms_sql import RO_PASSWORD, _exec, _psql_file, server  # noqa: E402,F401  (server: fixture)

REPO = Path(__file__).resolve().parents[1]
MIGRATIONS = [REPO / "services/orion-sql-db" / f"manual_migration_prediction_action_bet_{v}.sql" for v in ("v1", "shadow_v1")]
LAST_PLACED = "2026-12-26T07:09:00+00:00"
TAG = "zelda-body-v1:581932rows:20261028T222311Z"


def _shadow(p):
    return json.dumps({"p": p, "tag": TAG, "model": "transition_mlp",
                       "heads": {"died": 0.0641, "health_lost": 0.0356, "item_gained": 0.0428, "place_changed": 0.9581}})


# bet id, skill, place, p, result, outcome, shadow, minutes to its settle (None: still open, and placed last)
ROWS = [
    ("b1", "traverse", "zelda:0:104:W", 0.96, "success", "prediction_met", _shadow(0.95), 1),
    ("b2", "traverse", None, 0.42, "failure", "budget_expired", _shadow(2.4e-05), 2),
    ("b3", "enter", None, 0.28, "success", "prediction_met", None, 3),
    ("b4", "hold", None, 0.98, "success", "prediction_met", json.dumps({"p": "not a number", "tag": "odd"}), 4),
    ("b5", "traverse", None, 0.5, "failure", "budget_expired", json.dumps({"heads": {}}), 5),
    ("b6", "traverse", None, 0.5, "void", "never_settled", None, 6),
    ("b7", "traverse", None, 0.5, "abandoned", "a new word", None, 7),
    ("b8", "traverse", None, 0.5, None, None, None, None),
]


class AsOrion:
    """The runner's contract (csv text, exit code), over a login that is orion_readonly."""

    role = "orion_readonly"

    def __init__(self, conn):
        self.conn = conn

    def run(self, sql, flags):
        out = io.StringIO()
        try:
            with self.conn.cursor() as cur:
                cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH CSV HEADER", out)
        except psycopg2.Error as exc:
            return f"ERROR:  {exc}", 1
        return out.getvalue(), 0


@pytest.fixture()
def orion(server):  # noqa: F811
    name = f"play_{uuid.uuid4().hex[:10]}"
    _exec(server, f"CREATE DATABASE {name}")
    admin = {**server, "dbname": name}
    _exec(admin, f"""DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF;
        END $$; ALTER ROLE orion_readonly LOGIN PASSWORD '{RO_PASSWORD}'""")
    for path in MIGRATIONS:
        _psql_file(admin, path)
    for bet_id, skill, place, p, result, outcome, shadow, at in ROWS:
        _exec(admin, "INSERT INTO prediction_action_bet (bet_id, domain, body, skill, context, place, action, model, p, "
                     "p_baseline, level, counts, session_id, placed_at, settled_at, result, outcome, shadow) VALUES "
                     "(%s, 'retro:zelda', 'retro', %s, '{}', %s, '{}', 'action_beta_backoff', %s, 0.9, 'skill', '[]', 's1', "
                     "%s::timestamptz, '2026-12-26T07:00Z'::timestamptz + %s * interval '1 minute', %s, %s, %s::jsonb)",
              (bet_id, skill, place, p, LAST_PLACED if at is None else "2026-12-26T07:00Z", at, result, outcome, shadow))
    conn = psycopg2.connect(**{**admin, "user": "orion_readonly", "password": RO_PASSWORD})
    conn.autocommit = True
    try:
        yield admin, AsOrion(conn)
    finally:
        conn.close()
        _exec(server, f"DROP DATABASE {name} WITH (FORCE)")


def test_closed_before_the_grant_and_every_read_runs_after_it(orion):
    admin, runner = orion
    for sql in play.READS.values():
        with pytest.raises(RuntimeError, match="permission denied"):
            psql_rows(runner, sql)
    _psql_file(admin, REPO / play.GRANT_FILE)
    _psql_file(admin, REPO / play.GRANT_FILE)  # idempotent, as its header says
    rows = {part: psql_rows(runner, sql) for part, sql in play.READS.items()}

    counts = dict(rows["counts"][0])
    last_placed = counts.pop("last_placed")  # compared as a time: its text depends on the server's time zone
    assert datetime.fromisoformat(last_placed) == datetime.fromisoformat(LAST_PLACED)
    assert counts == {"n": "8", "open": "1", "never_settled": "1", "void": "1", "settled": "5"}
    assert [(r["skill"], r["successes"], r["failures"], r["newest_bet_id"]) for r in rows["skills"]] == [
        ("enter", "1", "0", "b3"), ("hold", "1", "0", "b4"), ("traverse", "1", "2", "b5")]
    assert [(r["bet_id"], float(r["shadow_p"] or -1)) for r in rows["misses"]] == [("b5", -1), ("b2", 2.4e-05)]
    # b4 and b5 have a blob with no usable chance: read, not carried, and no cast that could fail the whole read.
    shadow = rows["shadow rows"][0]
    assert (shadow["recent"], shadow["recent_with"], shadow["newest_bet_id"], shadow["newest_tag"]) == ("4", "2", "b2", TAG)

    text = "\n".join(play.render(rows, None, {"graded numbers": "not in this test"}))
    assert f"last bet placed {last_placed}." in text
    assert "1 rows carry a result this command does not know" in text
    assert "2 of the newest 4 settled acquire, hold, traverse bets carry a shadow chance" in text


def test_the_grant_leaves_the_raw_command_closed(orion):
    admin, runner = orion
    _psql_file(admin, REPO / play.GRANT_FILE)
    for column in ("action", "detail", "chosen_rank"):
        with pytest.raises(RuntimeError, match="permission denied"):
            psql_rows(runner, f"SELECT {column} FROM prediction_action_bet")


def test_the_blind_gate_names_each_column_that_is_lost_while_the_rest_stay_open(orion):
    """Orion's review of PR #5977, round 3: one open column was enough for the table to count as readable."""
    admin, _ = orion
    spec = importlib.util.spec_from_file_location("blind_live", REPO / "scripts/check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    named = gate.granted_columns((REPO / play.GRANT_FILE).read_text())
    assert len(named) == 17 and ("public.prediction_action_bet", "shadow") in named

    def read(sql):
        with psycopg2.connect(**admin) as conn, conn.cursor() as cur:
            cur.execute(sql)
            return [r[0] for r in cur.fetchall()]

    _psql_file(admin, REPO / play.GRANT_FILE)
    assert read(gate.closed_columns_sql(named)) == []
    _exec(admin, "REVOKE SELECT (p, shadow) ON prediction_action_bet FROM orion_readonly")
    assert "public.prediction_action_bet" in read(gate.READABLE_SQL)
    assert read(gate.closed_columns_sql(named)) == ["public.prediction_action_bet.p", "public.prediction_action_bet.shadow"]
    _exec(admin, "ALTER TABLE prediction_action_bet DROP COLUMN outcome")
    assert "public.prediction_action_bet.outcome" in read(gate.closed_columns_sql(named))
