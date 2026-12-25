"""The read-access files of 2026-12-24 against a REAL, throwaway Postgres (issues #4039, #5870, #5627, #5649, #5756).

They run as scripts/apply_orion_readonly_grant.py would run them, with its last checks and its row for Orion.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")

from orion import sql_migration_drift as drift  # noqa: E402
from orion.autonomy.prediction import EffectPosterior  # noqa: E402
from orion.autonomy.shed_act import arm_for, episode_id_for  # noqa: E402
from orion.autonomy.world_settlement import score_world_episode  # noqa: E402
from orion.hardware_watch.rules import TempPoint  # noqa: E402
from orion.temporal_self.sources import action_outcome  # noqa: E402
from tests.test_blind_experiment_arms_sql import _exec, server  # noqa: E402,F401  (server is a fixture)

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "scripts/sql"
HIDE = SQL / "2026-12-24_hide_cooling_arm_markers.sql"
FOUR = SQL / "2026-12-24_grant_orion_readonly_outages_closet_names_distill.sql"
RECORD = SQL / "2026-12-24_grant_orion_readonly_read_grant_applied.sql"
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql"
SKY = (SQL / "2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql").read_text()
TELLS = {"episode_id", "excluded_reason", "next_tick_salience", "observed_delta", "overlap", "terminal"}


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


T0 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
OUTCOMES = """id bigint, dispatch_id text, dispatch_frame_id text, feedback_frame_id text, dispatch_kind text, target_id text,
  signal_id text, direction text, observed_at timestamptz, created_at timestamptz, baseline float8, observed_after float8,
  observed_delta float8, predicted_delta float8, prediction_error float8, surprise_nats float8, posterior_mean float8,
  posterior_variance float8, posterior_n int, co_predictors int, latency_ms float8, claim_upheld bool, baseline_bin smallint,
  frame_dispatch_count int, surprise_kind text"""
EVENTS = """event_id text, day_id date, occurred_at timestamptz, source_kind text, source_table text, source_ref text,
  correlation_id text, subject_ref text, related_refs jsonb, label text, verdict text, payload_json jsonb, ingested_at timestamptz,
  late_unfolded bool, salience float8, surprise_nats float8"""
LOOPS = """outcome_id text, loop_id text, theme_key text, verdict text, actor text, note text, salience_at_close float8,
  weights_version text, features_at_close jsonb, created_at timestamptz, enqueued_at timestamptz"""


def _names(columns):
    return [part.split()[0] for part in columns.split(",")]


def _the_views_as_they_were(adm):
    _exec(adm, re.search(r"CREATE OR REPLACE FUNCTION orion_scope\.strip_arm_keys.*?\$fn\$;", SKY, re.S)[0])
    for table, columns, swap in (("substrate_action_outcomes", OUTCOMES, {}),
                                 ("temporal_self_event", EVENTS, {"payload_json": "payload_json - 'arm' AS payload_json"}),
                                 ("attention_loop_outcome", LOOPS, {"features_at_close": "orion_scope.strip_arm_keys(features_at_close) AS features_at_close"})):
        _exec(adm, f"CREATE TABLE {table} ({columns}, arm text)")
        _exec(adm, f"CREATE VIEW orion_scope.{table} AS SELECT {', '.join(swap.get(c, c) for c in _names(columns))} FROM public.{table}")
        _exec(adm, f"GRANT SELECT ON orion_scope.{table} TO orion_readonly, orion_hub")


def _insert(adm, table, row):
    values = [json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for v in row.values()]
    _exec(adm, f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})", values)


def _episode(i, arm):
    """An id that the real rule sends to this arm: the arm is a hash of the id."""
    return next(e for e in (episode_id_for(str(uuid.uuid5(uuid.NAMESPACE_OID, f"{i}-{n}"))) for n in range(1000)) if (arm_for(e) == "treated") == (arm == "treated"))


def _acts(adm, arms):
    """The real scorer over one act after another, each forecast from what the acts before it taught. The weather is the
    same whatever was drawn. Returns the keys of every loop outcome."""
    prior, keys = EffectPosterior.cold(), set()
    for i, arm in enumerate(arms):
        at = T0 + timedelta(hours=i)
        points = [TempPoint(at + timedelta(seconds=30 * k), 30.0 - (0.4 + 0.1 * i) * k / 40) for k in range(41)]
        ep = {"episode_id": _episode(i, arm), "arm": arm, "decided_at": at, "dispatch_kind": "self_regulate", "target_id": "pool:background_gpu",
              "open_loop_id": f"loop:{i}", "expected_effect": {"direction": "decrease", "predicted_delta": prior.mean},
              "settlement_state": "expired" if arm == "treated" else None,
              "settlement": {"ttl_sec": 900, "manipulation_check": {"started_at": at.isoformat() if arm == "treated" else None}}}
        score = score_world_episode(episode=ep, points=points, incidents=[], prior=prior, control_prior=None, now=at + timedelta(hours=1))
        record = score.record.model_dump(mode="json")
        row = {"id": i, "created_at": at, **{k: v for k, v in record.items() if k in (*_names(OUTCOMES), "arm")}}
        assert row["feedback_frame_id"] == f"world_settle:{row['dispatch_id']}" and not row.get("dispatch_frame_id")      # as the live rows look
        _insert(adm, "substrate_action_outcomes", row)
        event = action_outcome({**row, "observed_at": score.record.observed_at})
        _insert(adm, "temporal_self_event", {"event_id": event.event_id, "occurred_at": event.occurred_at, "source_kind": event.source_kind,
                                             "verdict": event.verdict, "payload_json": dict(event.payload), "surprise_nats": event.payload["surprise_nats"]})
        if arm == "treated":
            prior = EffectPosterior(mean=score.record.posterior_mean, variance=score.record.posterior_variance, n=score.record.posterior_n)
        # A second look at the same act with no reading at the end: the scorer leaves it out, and says why in one more key.
        for s in (score, score_world_episode(episode=ep, points=points[:5], incidents=[], prior=prior, control_prior=None, now=at + timedelta(hours=1))):
            if s.loop_outcome:
                keys |= set(s.loop_outcome["features_at_close"])
                _insert(adm, "attention_loop_outcome", {"outcome_id": f"cooling:{i}", "features_at_close": {**s.loop_outcome["features_at_close"],
                                                                                                             "next_tick_salience": 0.3, "kept": 4}})
    return keys


def _shown(adm, table):
    return _exec(adm, f"SELECT to_jsonb(v) FROM orion_scope.{table} v ORDER BY to_jsonb(v)::text")


def _row_marks(adm):
    return {f"{view}.{r[0].split()[0]}" for view, sql in _live().row_mark_queries() for r in _exec(adm, sql)}


def _live():
    return _apply()._live_check()


def test_nothing_the_views_show_depends_on_what_was_drawn(db):
    """Two histories with the same weather and other draws. After the file, Orion's rows are the same in both."""
    mod = _apply()
    _the_views_as_they_were(db)
    _insert(db, "substrate_action_outcomes", {"id": 99, "dispatch_kind": "act:make", "surprise_nats": 0.5, "posterior_n": 7, "predicted_delta": 0.1})
    _insert(db, "temporal_self_event", {"event_id": "other", "source_kind": "action_outcome", "surprise_nats": 0.5,
                                        "payload_json": {"dispatch_kind": "act:make", "surprise_nats": 0.5}})
    # An act that a self-inquiry run started would match both rules. None exists on 2026-12-25.
    _insert(db, "temporal_self_event", {"event_id": "both", "source_kind": "curiosity_run", "surprise_nats": 0.5, "payload_json": {
        "arm": "self_inquiry", "dispatch_kind": "self_regulate", "surprise_nats": 0.5, "prediction_error": 0.1}})
    for name, features in (("other", {"kept": 5}), ("list", ["overlap"]), ("scalar", 7), ("empty", None)):
        _exec(db, "INSERT INTO attention_loop_outcome (outcome_id, features_at_close) VALUES (%s, %s::jsonb)", (name, json.dumps(features) if features is not None else None))
    others = {t: len(_shown(db, t)) for t in ("substrate_action_outcomes", "temporal_self_event")}

    def histories():
        seen = []
        for arms in (("treated", "control", "treated", "control"), ("control", "control", "treated", "treated")):
            _exec(db, "DELETE FROM substrate_action_outcomes WHERE dispatch_kind = 'self_regulate'; "
                      "DELETE FROM temporal_self_event WHERE event_id NOT IN ('other', 'both'); DELETE FROM attention_loop_outcome WHERE outcome_id LIKE 'cooling%%'")
            keys = _acts(db, arms)
            seen.append({t: _shown(db, t) for t in others})
            assert keys | {"next_tick_salience"} == TELLS | {"arm"}         # a new key in the scorer needs a decision here
        return seen

    before = histories()
    assert before[0]["substrate_action_outcomes"] != before[1]["substrate_action_outcomes"]      # the leak is there to see
    assert before[0]["temporal_self_event"] != before[1]["temporal_self_event"]
    rules = _live().REGISTRY.row_rules()
    marks = {f"orion_scope.{t}.{n}" for t, rule in rules.items() for n in rule.names} | {f"orion_scope.attention_loop_outcome.features_at_close.{k}" for k in TELLS}
    assert _row_marks(db) == marks
    for _ in range(2):
        sql, why = mod.as_written_sql(HIDE.read_text())
        assert why == ""
        done = _run(db, sql)
        assert done.returncode == 0, done.stderr
    after = histories()
    assert after[0] == after[1] and all(len(after[0][t]) == n + 4 for t, n in others.items())
    assert _row_marks(db) == set()
    both, = _exec(db, "SELECT surprise_nats, payload_json FROM orion_scope.temporal_self_event WHERE event_id = 'both'")
    assert both[0] is None and set(both[1]) == {"dispatch_kind", "hidden"} and "are hidden" in both[1]["hidden"]
    # An empty value on these rows says that it was hidden, not that nothing was measured.
    said = _exec(db, "SET ROLE orion_readonly; SELECT obj_description(('orion_scope.' || t)::regclass, 'pg_class') FROM unnest(%s) t", (list(others),))
    assert len(said) == 2 and all("because they are hidden" in s for s, in said)
    for role in ("orion_readonly", "orion_hub"):
        for table, columns in (("substrate_action_outcomes", OUTCOMES), ("temporal_self_event", EVENTS), ("attention_loop_outcome", LOOPS)):
            assert _columns(db, f"orion_scope.{table}", role) == set(_names(columns))
    assert _exec(db, "SELECT surprise_nats, posterior_n, predicted_delta FROM orion_scope.substrate_action_outcomes WHERE id = 99") == [(0.5, 7, 0.1)]
    assert _exec(db, "SELECT surprise_nats, payload_json->>'surprise_nats' FROM orion_scope.temporal_self_event WHERE event_id = 'other'") == [(0.5, "0.5")]
    rows = dict(_exec(db, "SELECT DISTINCT outcome_id, features_at_close FROM orion_scope.attention_loop_outcome"))
    assert {k: v for k, v in rows.items() if not k.startswith("cooling")} == {"other": {"kept": 5}, "list": ["overlap"], "scalar": 7, "empty": None}
    assert all(v == {"kept": 4} for k, v in rows.items() if k.startswith("cooling"))


def test_the_older_files_make_the_same_three_views():
    """A re-run of an older file must not bring the marks back."""
    one = re.compile(r"VIEW (orion_scope\.(?:substrate_action_outcomes|attention_loop_outcome|temporal_self_event)) AS\s+(.+?;)", re.S)

    def views(*files):
        body = "\n".join(line for f in files for line in (SQL / f).read_text().splitlines() if not line.startswith("--"))
        return {name: " ".join(text.split()) for name, text in one.findall(body)}

    new = views(HIDE.name)
    assert len(new) == 3 and new == views("2026-11-30_grant_orion_readonly_sky_trail_hops.sql", "2026-11-18_blind_experiment_arms_orion_readonly.sql",
                                          "2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql")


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
        assert _exec(db, f"SET ROLE orion_readonly; SELECT count(*) FROM public.{table}") == [(0,)]      # a count works on named columns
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
    assert _run(db, _plain(mod, RECORD, mod.record_sql("scripts/sql/r.sql", "b1", "", mod.opened_by(RECORD.read_text())))).returncode == 0
    asked, why = mod.as_written_sql(grant, [], mod.record_sql("scripts/sql/a.sql", "b2", "yes to the prompt: it opens the secret thing"))
    assert why == "" and "secret thing" not in asked
    assert _run(db, asked).returncode == 0
    assert _run(db, plain("typed yes at a terminal")).returncode == 0
    refused = _run(db, plain("", "GRANT SELECT (id) ON public.dream_cycle TO orion_readonly;"))
    assert refused.returncode != 0 and "blind data" in refused.stderr              # no grant, so no row

    told = _exec(db, "SET ROLE orion_readonly; SELECT opened FROM orion_read_grant_applied WHERE grant_file = 'scripts/sql/r.sql'")
    assert told == [("public.orion_read_grant_applied (grant_file, file_blob, applied_at, approved_by, opened)",)]
    assert mod.opened_by("GRANT SELECT ON orion_scope.b, public.a TO orion_readonly; GRANT SELECT (X, y) ON public.c TO orion_readonly; "
                         "GRANT SELECT ON public.d TO someone_else; -- GRANT SELECT ON public.e TO orion_readonly") == "orion_scope.b; public.a; public.c (x, y)"
    seen = _exec(db, "SET ROLE orion_readonly; SELECT grant_file, file_blob, approved_by FROM orion_read_grant_applied WHERE applied_at <= now() ORDER BY applied_at")
    assert seen == [("scripts/sql/r.sql", "b1", "standing_yes"), ("scripts/sql/a.sql", "b2", "juniper_prompt"),
                    ("scripts/sql/it's.sql", "b10b", "juniper_typed")]
