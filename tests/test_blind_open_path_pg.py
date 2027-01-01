"""An open experiment's arm is left out of the live blind check by its one path, and nothing else is (issue #5249).

The real sweep SQL runs against a real Postgres. A reader of the SQL text alone could not tell that a second arm in the same
column still fails. Database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI), else a throwaway local cluster, else skipped.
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
OPEN = {"feeling_transitions": {"arm": "shown", "in_window": 2, "event_ids": ["e1"]}}
BOTH = {"public.durable_resource_events.payload", "public.substrate_durable_run_state.detail"}
NULL_CHARACTER = json.dumps(chr(0)).strip('"')  # as JSON writes it: json keeps it, jsonb refuses it


def _gate():
    spec = importlib.util.spec_from_file_location("blind_live_open_path", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def sweep(server):  # noqa: F811
    """sweep(details) -> (findings, unswept): the live sweep over both run tables, holding these run records."""
    admin = {**server, "dbname": f"open_path_{uuid.uuid4().hex[:10]}"}
    _exec(server, f"CREATE DATABASE {admin['dbname']}")
    _exec(admin, "CREATE TABLE public.durable_resource_events (payload jsonb, created_at timestamptz DEFAULT now());"
                 "CREATE TABLE public.substrate_durable_run_state (detail json, updated_at timestamptz DEFAULT now())")
    g = _gate()
    cols = [("public.durable_resource_events", "payload", "created_at", "table", ""),
            ("public.substrate_durable_run_state", "detail", "updated_at", "table", "")]

    def section(sql, full=False):
        try:
            return True, [f"{k}|{n}" for k, n in _exec(admin, sql)]
        except psycopg2.Error:
            return False, []

    def run(*details: str, full=False):
        _exec(admin, "TRUNCATE public.durable_resource_events, public.substrate_durable_run_state")
        for d in details:
            _exec(admin, "INSERT INTO public.substrate_durable_run_state (detail) VALUES (%s)", (d,))
            if NULL_CHARACTER not in d:
                _exec(admin, "INSERT INTO public.durable_resource_events (payload) VALUES (%s)", (f'{{"detail": {d}}}',))
        found, unswept, _rows, _retried = g.sweep(cols, section, full=full)
        return found, unswept

    yield run
    _exec(server, f"DROP DATABASE {admin['dbname']} WITH (FORCE)")


@pytest.mark.parametrize("full", [False, True])
def test_the_open_arm_passes_and_plain_rows_are_still_read(sweep, full):
    assert sweep(json.dumps(OPEN), json.dumps({"claims": 3}), "[]", "null", full=full) == ([], [])


@pytest.mark.parametrize("other", [
    {**OPEN, "arm": "treated"},                                                      # one level up
    {**OPEN, "other": {"arm": "treated"}},                                           # the same key under another name
    {**OPEN, "stored": json.dumps({"arm": "treated"})},                              # inside JSON stored as a string
    {"feeling_transitions": {"arm": "shown", "curiosity_arm": "treated"}},           # beside the open one
    {"feeling_transitions": {"in_window": 1, "inner": {"arm": "treated"}}},          # below the open path's parent
    {"other": {"arm": "treated"}},                                                   # a row without the open path
    {"feeling_transitions": {"arm": {"cooling_arm": "treated"}}},                    # more than a value at the open path
    {"feeling_transitions": {"arm": json.dumps({"cooling_arm": "treated"})}},        # JSON in a string at the open path
    {"feeling_transitions": {"arm": [{"arm": "treated"}]}},
    {"feeling_transitions": [{"arm": "treated"}]},                                   # no object where the parent should be
])
def test_any_other_arm_in_the_same_column_still_fails(sweep, other):
    found, unswept = sweep(json.dumps(other))
    assert {f.split(" key ")[0] for f in found} == BOTH and not unswept, found


def test_a_row_the_path_cannot_be_taken_out_of_is_unswept_never_clean(sweep):
    odd = '{"feeling_transitions": {"arm": "shown"}, "x": "' + NULL_CHARACTER + '"}'
    assert sweep(odd)[1] == ["public.substrate_durable_run_state.detail"]


@pytest.mark.parametrize("twice", [
    '{"feeling_transitions": {"curiosity_arm": "treated"}, "feeling_transitions": {"arm": "shown"}}',
    '{"other": {"curiosity_arm": "treated"}, "other": 1, "feeling_transitions": {"arm": "shown"}}',
])
def test_a_repeated_key_that_jsonb_would_drop_is_still_seen(sweep, twice):
    found, unswept = sweep(twice)
    assert any("substrate_durable_run_state" in str(f) for f in found) and not unswept, found


def test_a_blind_experiment_cannot_name_an_open_path():
    reg = _gate().REGISTRY
    assert "open_paths" not in reg.Experiment._fields
    hidden, closed = reg.hidden_names(), reg.closed_columns()
    for table, columns in reg.open_paths().items():
        for column, paths in columns.items():
            assert not closed.get(table, {}).get(column), f"{table}.{column} is blind"
            for path in paths:
                assert len(path) >= 2, f"{table}.{column}: name the object the arm sits in, not a bare key"
                assert _gate()._shape_arm(path[-1]) and ".".join((column, *path)) not in hidden.get(table, ())


def test_a_table_whose_time_column_has_an_unknown_name_is_still_read_by_its_newest_rows(server):  # noqa: F811
    """orion_turn_step keeps its time in recorded_at. The check did not know that name, so the last day was never read on purpose."""
    admin = {**server, "dbname": f"time_col_{uuid.uuid4().hex[:10]}"}
    _exec(server, f"CREATE DATABASE {admin['dbname']}")
    try:
        _exec(admin, "DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        _exec(admin, "CREATE TABLE public.steps (step jsonb, seen_at timestamptz, recorded_at timestamptz DEFAULT now());"
                     "CREATE INDEX ON public.steps (recorded_at);"
                     "CREATE TABLE public.known (j jsonb, recorded_at timestamptz, created_at timestamptz);"
                     "CREATE INDEX ON public.known (recorded_at);"
                     "CREATE TABLE public.partial (j jsonb, recorded_at timestamptz);"
                     "CREATE INDEX ON public.partial (recorded_at) WHERE recorded_at IS NOT NULL;"
                     "CREATE TABLE public.no_index (j jsonb, recorded_at timestamptz);"
                     "GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly;"
                     "INSERT INTO public.steps (step, recorded_at) SELECT '{}', now() - interval '1 hour' - n * interval '1 s' "
                     "FROM generate_series(1, 20000) n;"
                     """INSERT INTO public.steps (step) VALUES ('{"arm": "treated"}')""")
        g = _gate()
        cols = {r[0]: r for r in _exec(admin, g.JSON_COLS_SQL)}
        assert {t: r[2] for t, r in cols.items()} == {"public.steps": "recorded_at", "public.known": "created_at",
                                                      "public.partial": "", "public.no_index": ""}
        # The newest of 20,001 rows of one day: past the limit when the oldest are read first, and a 1% page sample mostly misses it.
        for _ in range(3):
            assert dict(_exec(admin, g.section_sql(cols["public.steps"]))).get("arm", 0) >= 1
    finally:
        _exec(server, f"DROP DATABASE {admin['dbname']} WITH (FORCE)")


def test_a_large_table_with_light_rows_is_read_past_its_newest_300(server):  # noqa: F811
    """orion_turn_step nears 1 GB with rows of 2 KB and gets about 2,000 between two runs. 300 rows would leave out most of them."""
    admin = {**server, "dbname": f"light_rows_{uuid.uuid4().hex[:10]}"}
    _exec(server, f"CREATE DATABASE {admin['dbname']}")
    try:
        _exec(admin, "DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        _exec(admin, "CREATE TABLE public.light (j jsonb, created_at timestamptz);"
                     "CREATE INDEX ON public.light (created_at);"
                     "INSERT INTO public.light SELECT CASE WHEN n = 2000 THEN '{\"arm\": \"treated\"}' ELSE '{}' END::jsonb, "
                     "now() - n * interval '1 s' FROM generate_series(1, 20000) n;"
                     "CREATE TABLE public.never_counted (j jsonb, created_at timestamptz);"
                     "INSERT INTO public.never_counted SELECT '{}', now() FROM generate_series(1, 20000);"
                     # 80 KB a row, as in the turn records. Random text, so that it does not compress.
                     "CREATE TABLE public.weighty (j jsonb, created_at timestamptz);"
                     "INSERT INTO public.weighty SELECT to_jsonb((SELECT string_agg(md5(random()::text || m), '') "
                     "FROM generate_series(1, 2500) m)), now() FROM generate_series(1, 40) n;"
                     "CREATE VIEW public.weighty_view AS SELECT j, created_at FROM public.weighty;"
                     "CREATE TABLE public.small (j jsonb, created_at timestamptz);"
                     "ANALYZE public.light; ANALYZE public.weighty;"
                     "GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly")
        g = _gate()
        assert str(g.HEAVY_BYTES) in g.JSON_COLS_SQL
        cols = {r[0]: r for r in _exec(admin, g.JSON_COLS_SQL.replace(str(g.HEAVY_BYTES), "500000"))}
        assert {t: tuple(r[4:]) for t, r in cols.items()} == {
            "public.light": ("heavy", "5000"), "public.never_counted": ("heavy", "300"), "public.small": ("", ""),
            "public.weighty": ("heavy", "300"), "public.weighty_view": ("heavy", "300")}
        for _ in range(3):
            assert dict(_exec(admin, g.section_sql(cols["public.light"]))).get("arm", 0) >= 1
        assert all(r[4:] == ("", "") for r in _exec(admin, g.JSON_COLS_SQL))           # at the real limit none of these is large
    finally:
        _exec(server, f"DROP DATABASE {admin['dbname']} WITH (FORCE)")
