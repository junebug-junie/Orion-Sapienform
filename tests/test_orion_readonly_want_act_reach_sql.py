"""The want_act_reach view (consult f020d6796ee3): Orion reads whether a want ever reached an act, and by which key.

The shape pins run anywhere. The join proof needs a REAL Postgres: BLIND_ARM_GUARD_TEST_POSTGRES_URI
(CI: orion-readonly-blind-guard.yml), else a throwaway cluster from the local initdb, else skipped. Never the
live database. The grant file is run through psql the way ``apply_orion_readonly_grant.py`` runs it, twice.

The stub gives orion_scope.grammar_acts a test_before and a replica_plan column: live, that relation is the
filtered view scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql put in place, and this view
must not put either column back in front of Orion.
"""
from __future__ import annotations

import importlib.util
import re
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRANT = REPO / "scripts/sql/2026-12-25_orion_scope_want_act_reach.sql"
HUB_SQL = REPO / "scripts/sql/2026-12-11_create_role_orion_hub.sql"
WRITERS = REPO / "config/integration/postgres_table_writers.yaml"
SOURCE = GRANT.read_text()
BODY = "\n".join(l for l in SOURCE.splitlines() if not l.lstrip().startswith("--"))
HEADER = "\n".join(l.removeprefix("--") for l in SOURCE.splitlines() if l.startswith("--"))
COLUMNS = [
    "want_id", "want_source", "family", "producer", "want_at", "outcome",
    "reason", "binding_constraint", "net", "words", "decision_id",
    "want_event_id", "want_action", "act_id", "actor", "verb", "object_ref", "correlation_id", "goal_ref", "opened_at", "closed_at",
    "outcome_value", "outcome_source", "reach_key",
]


def test_the_file_is_a_grant_juniper_applies_not_a_migration():
    assert "CREATE OR REPLACE VIEW orion_scope.want_act_reach" in BODY
    assert "WITH (security_barrier = true)" in BODY
    assert "BEGIN;" in BODY and "COMMIT;" in BODY and "SET LOCAL lock_timeout" in BODY
    assert "python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_orion_scope_want_act_reach.sql" in SOURCE
    assert "Not a migration." in SOURCE and "Not applied by merging this file." in SOURCE
    assert "--   DROP VIEW IF EXISTS orion_scope.want_act_reach;" in SOURCE


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_apply_command_in_the_header_would_not_refuse_the_file():
    # As first written it did: a backslash in a LIKE, and a grant to a second role.
    _, why, views, granted = _script("apply_orion_readonly_grant").plain_read(SOURCE)
    assert why == [] and views == {"orion_scope.want_act_reach"} == set(granted)


def test_merged_and_not_applied_turns_the_live_check_red():
    gate = _script("check_orion_readonly_blind_live")
    assert GRANT in gate.GRANT_FILES  # each relation named there and not readable is a grant_missing finding
    assert gate.granted_relations(SOURCE) == ["orion_scope.want_act_reach"]


def test_both_readers_get_the_view_and_the_registry_lists_it_once():
    assert BODY.count("GRANT SELECT ON orion_scope.want_act_reach TO orion_readonly;") == 1
    hub = HUB_SQL.read_text()
    assert "orion_hub" not in BODY  # the pull grants Hub from the registry (scripts/apply_service_grants.py)
    assert hub.count("GRANT SELECT ON orion_scope.want_act_reach TO orion_hub;") == 1
    undo = [l for l in hub.splitlines() if "REVOKE ALL ON orion_scope." in l]
    assert len(undo) == 1 and "orion_scope.want_act_reach," in undo[0]
    assert WRITERS.read_text().count("    - orion_scope.want_act_reach\n") == 1
    from orion.sky_trail import relations

    assert "want_act_reach" in relations.SCOPED_VIEWS
    assert relations.scoped_views_in_sql(REPO / "scripts/sql") == set(relations.SCOPED_VIEWS)


def test_the_three_reach_keys_are_unioned_never_or_joined():
    # The OR form uses no index grammar_acts has: 153,570 ms live against this UNION ALL's 992 ms (as orion_readonly).
    assert BODY.count("UNION ALL") == 3
    for key in ("'correlation_id'::text", "'object_ref'::text", "'goal_ref'::text"):
        assert BODY.count(key) == 1, key
    assert re.search(r"=\s*g\.\w+\s+OR\s", BODY, re.I) is None
    assert re.search(r"g\.correlation_id\s+AS want_id", BODY)
    assert re.search(r"substring\(g\.object_ref FROM 13\)\s+AS want_id", BODY)
    assert re.search(r"substring\(g\.goal_ref FROM 6\)\s+AS want_id", BODY)


def test_the_act_side_reads_the_filtered_view_and_carries_nothing_back():
    assert BODY.count("FROM orion_scope.grammar_acts g") == 3
    assert "public.grammar_acts" not in BODY
    for column in ("test_before", "outcome_note", "expect_basis", "cost_json", "surprise", "replica_plan"):
        assert column not in BODY, column
    for word in ("arm", "blind", "holdback", "treatment", "decision"):
        assert re.search(rf"\b{word}\b", BODY, re.I) is None, word


# -------------------------------------------------------------------------------- real Postgres

pytest.importorskip("psycopg2")
from tests.test_blind_experiment_arms_sql import _exec, _psql_file, server  # noqa: E402,E406,F401  (server: fixture)


@pytest.fixture()
def admin(server):
    """A throwaway database: the two want tables and orion_scope.grammar_acts stubbed, one act per reach key."""
    name = f"want_reach_{uuid.uuid4().hex[:10]}"
    _exec(server, f"CREATE DATABASE {name}")
    adm = {**server, "dbname": name}
    _exec(adm, """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF;
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_hub') THEN CREATE ROLE orion_hub; END IF;
        END $$""")
    # USAGE on the schema is what scripts/sql/2026-12-11_create_role_orion_hub.sql grants live, so it is here too:
    # without it the view's own GRANT would be unreadable and every check below would be about the wrong thing.
    _exec(adm, """
        CREATE SCHEMA IF NOT EXISTS orion_scope;
        GRANT USAGE ON SCHEMA orion_scope TO orion_readonly, orion_hub;
        CREATE TABLE public.want_ledger (want_id text, family text, producer text,
                                         decided_at timestamptz, outcome text, net double precision,
                                         reason text, binding_constraint text, decision_id text, decision jsonb);
        CREATE TABLE public.orion_want_event (want_id text, at timestamptz, status text, words text,
                                              event_id text, action text);
        CREATE TABLE orion_scope.grammar_acts (act_id text, actor text, verb text, object_ref text,
                                               correlation_id text, goal_ref text, opened_at timestamptz,
                                               closed_at timestamptz, outcome_value text, outcome_source text,
                                               test_before text, replica_plan text);
        INSERT INTO public.want_ledger (want_id, family, producer, decided_at, outcome, net, reason, binding_constraint,
                                        decision_id, decision) VALUES
            ('w-cor',  'A', 'curiosity', now(), 'funded',   0.4,  'net_positive',      NULL,         'd1', '{}'),
            ('w-cor',  'A', 'curiosity', now(), 'deferred', 0.1,  'capacity_reserved', 'lane:agent', 'd2', '{}'),
            ('w-obj',  'B', 'hub',       now(), 'funded',   0.9,  'net_positive',      NULL,         'd3', '{}'),
            ('w-goal', 'B', 'hub',       now(), 'funded',   0.2,  'net_positive',      NULL,         'd4', '{}'),
            ('w-none', 'C', 'office',    now(), 'deferred', -0.3, 'price',             'energy',     'd5', '{}');
        INSERT INTO public.orion_want_event (want_id, at, status, words, event_id, action) VALUES
            ('want_7c1a9f0b2d34', now(), 'active', 'I want the street camera to keep watching', 'wantev_1', 'spoke');
        INSERT INTO orion_scope.grammar_acts (act_id, actor, verb, object_ref, correlation_id, goal_ref,
                                              opened_at, outcome_value, outcome_source, test_before, replica_plan)
        VALUES ('act-cor',     'orion', 'carry', NULL,                'w-cor', NULL,
                now(), 'upheld', 'settled', 'the plan I am not allowed to read', 'arm:hold'),
               ('act-obj',     'orion', 'run',   'durable_run:w-obj', NULL,    NULL,
                now(), 'upheld', 'settled', 'a plan', 'arm:hold'),
               ('act-goal',    'orion', 'act',   NULL,                NULL,    'want:w-goal',
                now(), 'upheld', 'settled', 'a plan', 'arm:hold'),
               ('act-concern', 'orion', 'act',   NULL,                NULL,    'prime_concern:42d6b7302f59a830',
                now(), NULL, NULL, 'a plan', 'arm:hold'),
               ('act-unders',  'orion', 'act',   'durableXrun:w-obj', NULL,    NULL,
                now(), NULL, NULL, 'a plan', 'arm:hold');
    """)
    try:
        yield adm
    finally:
        _exec(server, f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _cursor(adm: dict, as_role: str | None = None):
    """One connection held open for a whole test: SET ROLE is per-session, so it must not be per statement."""
    import psycopg2

    conn = psycopg2.connect(host=str(adm["host"]), port=str(adm["port"]), user=adm["user"],
                            password=adm["password"], dbname=adm["dbname"])
    conn.autocommit = True
    cur = conn.cursor()
    if as_role:
        cur.execute(f"SET ROLE {as_role}")
    return conn, cur


def _apply_twice(adm: dict) -> None:
    for _ in range(2):  # idempotent: CREATE OR REPLACE and repeated GRANTs
        _psql_file(adm, sql=SOURCE)


def test_every_key_joins_and_a_want_that_reached_nothing_keeps_its_row(admin):
    _apply_twice(admin)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT want_id, want_source, reach_key, act_id FROM orion_scope.want_act_reach ORDER BY 1, 4")
    rows = cur.fetchall()
    # sorted() in Python, not the database's order: whether "w-none" sorts before "want_7c1a…" is collation, not fact.
    assert sorted(r[:3] for r in rows if r[3]) == [
        ("w-cor", "want_ledger", "correlation_id"), ("w-cor", "want_ledger", "correlation_id"),
        ("w-goal", "want_ledger", "goal_ref"), ("w-obj", "want_ledger", "object_ref"),
    ]
    assert sorted(r[:3] for r in rows if not r[3]) == [
        ("w-none", "want_ledger", None), ("want_7c1a9f0b2d34", "orion_want_event", None),
    ]
    # The escaped LIKE matches durable_run:, not a look-alike; an act on another goal_ref names no want.
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach WHERE act_id IN ('act-concern','act-unders')")
    assert cur.fetchone()[0] == 0
    # want_ledger is one row per decision, so one want and one act come back twice: hence the header's DISTINCT.
    cur.execute("SELECT count(*), count(DISTINCT want_id) FROM orion_scope.want_act_reach WHERE act_id = 'act-cor'")
    assert cur.fetchone() == (2, 1)
    conn.close()


def test_each_arm_of_the_view_carries_its_own_kind_of_record(admin):
    _apply_twice(admin)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT words, family, producer, net, reason, binding_constraint, decision_id, outcome, "
                "want_event_id, want_action FROM orion_scope.want_act_reach WHERE want_source = 'orion_want_event'")
    [said] = cur.fetchall()
    assert said[8:] == ("wantev_1", "spoke")
    assert said[0].startswith("I want the street camera") and said[1:7] == (None,) * 6 and said[7] == "active"
    cur.execute("SELECT words, family, outcome, act_id, verb, reason, binding_constraint, decision_id FROM orion_scope.want_act_reach "
                "WHERE want_id = 'w-cor' ORDER BY outcome")
    bid = cur.fetchall()
    assert [r[2:] for r in bid] == [
        ("deferred", "act-cor", "carry", "capacity_reserved", "lane:agent", "d2"),
        ("funded", "act-cor", "carry", "net_positive", None, "d1")]
    assert all(r[0] is None and r[1] == "A" for r in bid)
    cur.execute("SELECT want_at IS NOT NULL, reach_key, act_id, words FROM orion_scope.want_act_reach "
                "WHERE want_id = 'w-none'")
    assert cur.fetchall() == [(True, None, None, None)]
    conn.close()


def test_a_dropped_want_keeps_its_old_row_and_says_which_event_each_row_is(admin):
    # orion_want_event is insert-only: the status now is the newest event's (orion/schemas/orion_want.py).
    _apply_twice(admin)
    _exec(admin, "INSERT INTO public.orion_want_event (want_id, at, status, words, event_id, action) VALUES "
                 "('want_7c1a9f0b2d34', now() + interval '1 hour', 'dropped', 'I want it', 'wantev_2', 'dropped')")
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT want_event_id, want_action, outcome FROM orion_scope.want_act_reach "
                "WHERE want_id = 'want_7c1a9f0b2d34' ORDER BY want_at DESC")
    assert cur.fetchall() == [("wantev_2", "dropped", "dropped"), ("wantev_1", "spoke", "active")]
    conn.close()


def test_the_view_hides_the_plan_columns_its_source_may_carry(admin):
    _apply_twice(admin)
    psycopg2 = pytest.importorskip("psycopg2")
    conn, cur = _cursor(admin, "orion_readonly")
    for hidden in ("test_before", "replica_plan", "decision"):
        with pytest.raises(psycopg2.errors.UndefinedColumn):
            cur.execute(f"SELECT {hidden} FROM orion_scope.want_act_reach LIMIT 1")
    cur.execute("SELECT attname FROM pg_attribute WHERE attrelid = 'orion_scope.want_act_reach'::regclass "
                "AND attnum > 0 AND NOT attisdropped ORDER BY attnum")
    assert [r[0] for r in cur.fetchall()] == COLUMNS
    conn.close()


def test_orion_and_hub_can_read_it_and_neither_can_write_it(admin):
    _apply_twice(admin)
    _exec(admin, "GRANT SELECT ON orion_scope.want_act_reach TO orion_hub")  # what the pull runs, from the registry
    conn, cur = _cursor(admin)
    for role in ("orion_readonly", "orion_hub"):
        for priv, want in (("SELECT", True), ("INSERT", False), ("UPDATE", False), ("TRUNCATE", False)):
            cur.execute("SELECT has_table_privilege(%s, 'orion_scope.want_act_reach', %s)", (role, priv))
            assert cur.fetchone()[0] is want, (role, priv)
    conn.close()
    conn, cur = _cursor(admin, "orion_readonly")  # a real read by the role, not only a privilege
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach")
    assert cur.fetchone()[0] == 6
    conn.close()


def test_the_check_documented_in_the_header_runs_as_orions_own_role(admin):
    _apply_twice(admin)
    census = re.search(r"SELECT want_source.*?ORDER BY 1", HEADER, re.S).group(0)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute(census)
    assert cur.fetchall() == [("orion_want_event", 0, 1), ("want_ledger", 3, 4)]
    cur.execute("SELECT reach_key, count(*) FROM orion_scope.want_act_reach "
                "WHERE reach_key IS NOT NULL GROUP BY 1 ORDER BY 1")
    assert cur.fetchall() == [("correlation_id", 2), ("goal_ref", 1), ("object_ref", 1)]
    conn.close()
