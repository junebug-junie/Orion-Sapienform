"""The read-access files of 2026-12-24 against a REAL, throwaway Postgres (issues #4039, #5870, #5627, #5649, #5756).

They run as scripts/apply_orion_readonly_grant.py would run them, with its last checks and its row for Orion.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import uuid
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")

from orion import sql_migration_drift as drift  # noqa: E402
from tests.test_blind_experiment_arms_sql import _exec, server  # noqa: E402,F401  (server is a fixture)

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "scripts/sql"
HIDE = SQL / "2026-12-24_hide_cooling_arm_markers.sql"
FOUR = SQL / "2026-12-24_grant_orion_readonly_outages_closet_names_distill.sql"
RECORD = SQL / "2026-12-24_grant_orion_readonly_read_grant_applied.sql"
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql"
SKY = (SQL / "2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql").read_text()
TELLS = {"episode_id", "next_tick_salience", "observed_delta", "overlap", "terminal"}


def _apply():
    spec = importlib.util.spec_from_file_location("apply_closeout", ROOT / "scripts/apply_orion_readonly_grant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def db(server):  # noqa: F811
    name = f"closeout_{uuid.uuid4().hex[:10]}"
    _exec(server, f"CREATE DATABASE {name}")
    adm = {**server, "dbname": name}
    for role in ("orion_readonly", "orion_hub"):
        _exec(adm, f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    _exec(adm, "CREATE SCHEMA orion_scope; GRANT USAGE ON SCHEMA orion_scope TO orion_readonly, orion_hub")
    try:
        yield adm
    finally:
        _exec(server, f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _run(adm, sql):
    return subprocess.run(["psql", "-X", "-h", str(adm["host"]), "-p", str(adm["port"]), "-U", adm["user"], "-d", adm["dbname"],
                           "-v", "ON_ERROR_STOP=1"], input=sql, text=True, capture_output=True, env={**os.environ, "PGPASSWORD": adm["password"]})


def _columns(adm, rel, role="orion_readonly"):
    return {r[0] for r in _exec(adm, """SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0
        AND NOT attisdropped AND has_column_privilege(%s, attrelid, attnum, 'SELECT')""", (rel, role))}


def _the_views_as_they_were(adm):
    columns = re.search(r"AS\nSELECT ([^;]+?)\nFROM public\.substrate_action_outcomes;", HIDE.read_text())[1].split(", ")
    strip = re.search(r"CREATE OR REPLACE FUNCTION orion_scope\.strip_arm_keys.*?\$fn\$;", SKY, re.S)[0]
    _exec(adm, strip)
    _exec(adm, f"CREATE TABLE substrate_action_outcomes ({', '.join(c + ' text' for c in [*columns, 'frame_dispatch_count', 'arm'])})")
    _exec(adm, "CREATE VIEW orion_scope.substrate_action_outcomes AS SELECT "
               f"{', '.join([*columns[:-1], 'frame_dispatch_count', columns[-1]])} FROM public.substrate_action_outcomes")
    plain = "outcome_id, loop_id, theme_key, verdict, actor, note, salience_at_close, weights_version"
    _exec(adm, f"CREATE TABLE attention_loop_outcome ({plain.replace(',', ' text,')} text, features_at_close jsonb, created_at text, enqueued_at text)")
    _exec(adm, f"CREATE VIEW orion_scope.attention_loop_outcome AS SELECT {plain}, orion_scope.strip_arm_keys(features_at_close) AS features_at_close, "
               "created_at, enqueued_at FROM public.attention_loop_outcome")
    _exec(adm, "GRANT SELECT ON orion_scope.substrate_action_outcomes, orion_scope.attention_loop_outcome TO orion_readonly, orion_hub")
    _exec(adm, """INSERT INTO attention_loop_outcome (outcome_id, features_at_close) VALUES
        ('cooling', '{"arm": "treated", "episode_id": "e", "next_tick_salience": 1, "observed_delta": 2, "overlap": 3, "terminal": true, "kept": 4}'),
        ('other', '{"kept": 5}'), ('list', '["overlap"]'), ('scalar', '7'), ('empty', NULL)""")
    return columns


def test_the_cooling_arm_is_gone_from_both_views_and_both_logins_keep_their_read(db):
    mod = _apply()
    columns = _the_views_as_they_were(db)
    _exec(db, "CREATE TABLE harmless (id int)")
    other, _ = mod.as_written_sql("GRANT SELECT (id) ON public.harmless TO orion_readonly;")
    blocked = _run(db, other)       # until the view is replaced, no other file goes through
    assert blocked.returncode != 0 and "substrate_action_outcomes.frame_dispatch_count" in blocked.stderr
    for _ in range(2):
        sql, why = mod.as_written_sql(HIDE.read_text())
        assert why == ""
        done = _run(db, sql)
        assert done.returncode == 0, done.stderr
    for role in ("orion_readonly", "orion_hub"):
        assert _columns(db, "orion_scope.substrate_action_outcomes", role) == set(columns)
        assert "features_at_close" in _columns(db, "orion_scope.attention_loop_outcome", role)
    rows = dict(_exec(db, "SELECT outcome_id, features_at_close FROM orion_scope.attention_loop_outcome"))
    assert rows == {"cooling": {"kept": 4}, "other": {"kept": 5}, "list": ["overlap"], "scalar": 7, "empty": None}
    assert _run(db, other).returncode == 0


def test_the_older_files_make_the_same_two_views():
    """A re-run of either older file must not bring the marks back."""
    one = re.compile(r"VIEW (orion_scope\.(?:substrate_action_outcomes|attention_loop_outcome)) AS\s+(.+?;)", re.S)
    new = {name: " ".join(body.split()) for name, body in one.findall(HIDE.read_text())}
    old = {name: " ".join(body.split()) for name, body in
           one.findall((SQL / "2026-11-30_grant_orion_readonly_sky_trail_hops.sql").read_text()) + one.findall(SKY)}
    assert len(new) == 2 and new == old
    assert all(f"'{key}'" in new["orion_scope.attention_loop_outcome"] for key in TELLS)


def _plain(mod, path, record=""):
    run, why, views, granted = mod.plain_read(path.read_text())
    assert why == [] and not views and not any(granted.values())      # the standing yes covers it: named columns only
    return mod.guarded_sql(run, set(granted), mod._blind_columns_sql(), record)


def test_the_four_tables_open_their_named_columns_and_nothing_added_later(db):
    mod = _apply()
    named = {t: {c.strip() for c in cols.split(",")} for cols, t in
             re.findall(r"GRANT SELECT \(([^)]+)\)\s+ON public\.(\w+) TO", FOUR.read_text())}
    assert set(named) == {"equilibrium_service_transitions", "closet_env_sample", "referent_alias", "episode_distill_run"}
    for table, cols in named.items():
        _exec(db, f"CREATE TABLE {table} ({', '.join(c + ' text' for c in sorted(cols))}, payload_json text)")
    for _ in range(2):
        done = _run(db, _plain(mod, FOUR))
        assert done.returncode == 0, done.stderr
    for table, cols in named.items():
        assert _columns(db, f"public.{table}") == cols
        assert _exec(db, "SELECT has_any_column_privilege('orion_readonly', %s, 'INSERT, UPDATE')", (table,)) == [(False,)]


def test_each_applied_file_leaves_one_row_orion_can_read(db):
    mod = _apply()
    _exec(db, "CREATE TABLE harmless (id int); CREATE TABLE dream_cycle (id int, arm text)")
    grant = "GRANT SELECT (id) ON public.harmless TO orion_readonly;"
    plain = lambda how, text=grant: mod.guarded_sql([text.rstrip(";")], {text.split()[4]}, mod._blind_columns_sql(),  # noqa: E731
                                                    mod.record_sql("scripts/sql/it's.sql", "b10b", how))
    early = _run(db, plain(""))
    assert early.returncode == 0 and "not recorded for Orion" in early.stderr      # no table yet: the grant still goes through
    assert "id" in _columns(db, "public.harmless")

    assert drift.auto_apply_refusals(MIGRATION.read_text()) == []
    for _ in range(2):
        _exec(db, MIGRATION.read_text())
    assert _columns(db, "public.orion_read_grant_applied") == set()
    assert _run(db, _plain(mod, RECORD, mod.record_sql("scripts/sql/r.sql", "b1", ""))).returncode == 0
    asked, why = mod.as_written_sql(grant, [], mod.record_sql("scripts/sql/a.sql", "b2", "yes to the prompt: it opens the secret thing"))
    assert why == "" and "secret thing" not in asked
    assert _run(db, asked).returncode == 0
    assert _run(db, plain("typed yes at a terminal")).returncode == 0
    refused = _run(db, plain("", "GRANT SELECT (id) ON public.dream_cycle TO orion_readonly;"))
    assert refused.returncode != 0 and "blind data" in refused.stderr              # no grant, so no row

    seen = _exec(db, "SET ROLE orion_readonly; SELECT grant_file, file_blob, approved_by FROM orion_read_grant_applied WHERE applied_at <= now() ORDER BY applied_at")
    assert seen == [("scripts/sql/r.sql", "b1", "standing_yes"), ("scripts/sql/a.sql", "b2", "juniper_prompt"),
                    ("scripts/sql/it's.sql", "b10b", "juniper_typed")]
