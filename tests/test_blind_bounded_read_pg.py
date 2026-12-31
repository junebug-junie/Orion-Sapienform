"""Two tables get a blind-check read of fixed size (BOUNDED_READS). It must stay small as the table grows, and still find an arm.

The real sweep SQL runs against a real Postgres. Database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI), else a throwaway local
cluster, else skipped.
"""
from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from tests.test_blind_experiment_arms_sql import _exec, server  # noqa: E402,F401  (server: fixture)

ROOT = Path(__file__).resolve().parents[1]
STEP = ("public.orion_turn_step", "step", "", "table", "")
RECALL = ("public.recall_telemetry", "timings_ms", "created_at", "table", "")
PAD = "x" * 700   # about 10 rows a page, as live
ARM = json.dumps({"cooling_arm": "treated"})


def _gate():
    spec = importlib.util.spec_from_file_location("blind_live_bounded", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def db(server):  # noqa: F811
    admin = {**server, "dbname": f"bounded_{uuid.uuid4().hex[:10]}"}
    _exec(server, f"CREATE DATABASE {admin['dbname']}")
    _exec(admin, "CREATE TABLE public.orion_turn_step (step jsonb, recorded_at timestamptz);"
                 "CREATE INDEX ON public.orion_turn_step (recorded_at);"
                 "CREATE TABLE public.recall_telemetry (timings_ms jsonb, created_at timestamptz)")
    for table, column, at in (("orion_turn_step", "step", "recorded_at"), ("recall_telemetry", "timings_ms", "created_at")):
        _exec(admin, f"INSERT INTO public.{table} ({column}, {at}) SELECT jsonb_build_object('pad', %s::text), "
                     "now() - (20000 - g) * interval '1 minute' FROM generate_series(1, 20000) g", (PAD,))
        _exec(admin, f"ANALYZE public.{table}")
    yield admin
    _exec(server, f"DROP DATABASE {admin['dbname']} WITH (FORCE)")


def _pages(node: dict) -> int:
    return node.get("Shared Hit Blocks", 0) + node.get("Shared Read Blocks", 0)


@pytest.mark.parametrize("col", [STEP, RECALL])
def test_the_read_is_small_and_never_scans_the_table(db, col):
    g = _gate()
    query = g.section_sql(col).split(";\n", 1)[1]
    plan = _exec(db, "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query)[0][0]
    plan = json.loads(plan) if isinstance(plan, str) else plan
    assert "Seq Scan" not in json.dumps(plan)
    total = _exec(db, f"SELECT pg_relation_size('{col[0]}') / 8192")[0][0]
    assert total > 1500, "the table must be much larger than the read, or this proves nothing"
    assert _pages(plan[0]["Plan"]) < 3 * g.BOUNDED_PAGES + 400, _pages(plan[0]["Plan"])


@pytest.mark.parametrize("col", [STEP, RECALL])
def test_an_arm_in_the_newest_row_is_found(db, col):
    g = _gate()
    at = "recorded_at" if col is STEP else "created_at"
    _exec(db, f"INSERT INTO {col[0]} ({col[1]}, {at}) VALUES (%s, now())", (ARM,))
    found, unswept, rows, _ = g.sweep([col], lambda sql, full=False: (True, [f"{k}|{n}" for k, n in _exec(db, sql)]))
    assert found == [f"{col[0]}.{col[1]} key cooling_arm (1 matches)"] or found == [f"{col[0]}.{col[1]} key cooling_arm (2 matches)"]
    assert not unswept and rows > 1000


@pytest.mark.parametrize("col", [STEP, RECALL])
def test_the_random_part_reaches_the_old_rows(db, col):
    """Every old row holds an arm and no new one does: only the random part can find it."""
    g = _gate()
    at = "recorded_at" if col is STEP else "created_at"
    _exec(db, f"TRUNCATE {col[0]}")
    _exec(db, f"INSERT INTO {col[0]} ({col[1]}, {at}) SELECT jsonb_build_object(CASE WHEN g <= 10000 THEN 'cooling_arm' ELSE 'pad' END, "
              "%s::text), now() - (20000 - g) * interval '1 minute' FROM generate_series(1, 20000) g", (PAD,))
    found, unswept, _, _ = g.sweep([col], lambda sql, full=False: (True, [f"{k}|{n}" for k, n in _exec(db, sql)]))
    assert len(found) == 1 and "cooling_arm" in found[0] and not unswept


def test_a_small_or_empty_table_and_a_full_run_still_read_everything(db):
    g = _gate()
    run = lambda sql, full=False: (True, [f"{k}|{n}" for k, n in _exec(db, sql)])  # noqa: E731
    assert g.sweep([STEP, RECALL], run, full=True)[2] == 40000
    _exec(db, "TRUNCATE public.orion_turn_step, public.recall_telemetry")
    assert g.sweep([STEP, RECALL], run) == ([], [], 0, 0)
    _exec(db, "INSERT INTO public.recall_telemetry VALUES (%s, now())", (ARM,))
    found, unswept, rows, _ = g.sweep([STEP, RECALL], run)
    assert found and not unswept and rows == 2
