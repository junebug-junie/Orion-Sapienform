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
    "outcome_value", "outcome_source", "reach_key", "shadow", "producer_has_matched",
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


def test_the_files_text_is_a_plain_read():
    # As first written it was not: a backslash in a LIKE, and a grant to a second role. The table check is a later step:
    # test_the_grant_script_refuses_it_without_junipers_yes_and_runs_it_with_one.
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


def test_the_reach_keys_are_unioned_never_or_joined():
    # The OR form uses no index grammar_acts has: 153,570 ms live against this UNION ALL's 992 ms (as orion_readonly).
    assert BODY.count("UNION ALL") == 6
    for key in ("'correlation_id'::text", "'object_ref'::text", "'goal_ref'::text", "'want_object_ref'::text",
                "'want_event_ref'::text", "'outreach_decision'::text"):
        assert BODY.count(key) == 1, key
    assert re.search(r"=\s*g\.\w+\s+OR\s", BODY, re.I) is None
    assert re.search(r"g\.correlation_id\s+AS want_id", BODY)
    assert re.search(r"substring\(g\.object_ref FROM 13\)\s+AS want_id", BODY)
    assert re.search(r"substring\(g\.goal_ref FROM 6\)\s+AS want_id", BODY)


def test_the_act_side_reads_the_filtered_view_and_carries_nothing_back():
    assert len(re.findall(r"(?:FROM|JOIN) orion_scope\.grammar_acts g\b", BODY)) == 5
    assert "public.grammar_acts" not in BODY
    for column in ("test_before", "outcome_note", "expect_basis", "cost_json", "surprise", "replica_plan"):
        assert column not in BODY, column
    # want_ledger's JSON is read for two refs of the want, and for nothing else.
    assert set(re.findall(r"\bdecision\b[^,\n]*?'\{[\w,]+\}'", BODY)) == {
        "decision #>> '{want,object_ref}'", "decision #>> '{want,event_ref}'"}
    rest = re.sub(r"\bdecision #>> '\{want,(?:object|event)_ref\}'", "", BODY)
    for word in ("arm", "blind", "holdback", "treatment", "decision"):
        assert re.search(rf"\b{word}\b", rest, re.I) is None, word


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
                                         reason text, binding_constraint text, decision_id text, decision jsonb,
                                         shadow boolean NOT NULL DEFAULT true);
        CREATE TABLE public.orion_want_event (want_id text, at timestamptz, status text, words text,
                                              event_id text, action text);
        CREATE TABLE public.endogenous_outreach_decisions (decision_id text, outreach boolean, correlation_id text,
                                                           result_json jsonb);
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
    # starts_with matches durable_run:, not a look-alike; an act on another goal_ref names no want.
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach WHERE act_id IN ('act-concern','act-unders')")
    assert cur.fetchone()[0] == 0
    # want_ledger is one row per decision, so one want and one act come back twice: hence the header's DISTINCT.
    cur.execute("SELECT count(*), count(DISTINCT want_id) FROM orion_scope.want_act_reach WHERE act_id = 'act-cor'")
    assert cur.fetchone() == (2, 1)
    conn.close()


def _add_ref_wants(adm: dict) -> None:
    """A painting, a camera ask with two bids, a producer that shares only a thing (juniper), and a producer that never matches."""
    _exec(adm, """
        INSERT INTO public.want_ledger (want_id, family, producer, decided_at, outcome, decision_id, shadow, decision) VALUES
            ('p-old', 'thought.painting', 'orion-thought.painting_self_start', now() - interval '2 days', 'deferred', 'p0', true,
             '{"want": {"object_ref": "durable_run:reverie-visual-none"}}'),
            ('p-1', 'thought.painting', 'orion-thought.painting_self_start', now() - interval '1 day', 'funded', 'p1', true,
             '{"want": {"object_ref": "durable_run:reverie-visual-1"}}'),
            ('p-new', 'thought.painting', 'orion-thought.painting_self_start', now(), 'deferred', 'p2', false,
             '{"want": {"object_ref": "durable_run:reverie-visual-none2"}}'),
            ('v-1', 'vision.ask', 'orion-sql-writer.ask_events.binding', now(), 'deferred', 'v1', true,
             '{"want": {"object_ref": "vision_individual:7", "event_ref": "orion_ask:ask-1"}}'),
            ('v-1', 'vision.ask', 'orion-sql-writer.ask_events.binding', now(), 'funded', 'v2', true,
             '{"want": {"object_ref": "vision_individual:7", "event_ref": "orion_ask:ask-1"}}'),
            ('s-1', 'hub.outreach', 'orion-hub.outreach.binding', now(), 'funded', 's1', true,
             '{"want": {"object_ref": "juniper"}}'),
            ('prime-1', 'prime', 'orion-mind.prime', now(), 'funded', 'm1', true, '{"want": {"object_ref": "prime_act:x"}}');
        INSERT INTO orion_scope.grammar_acts (act_id, actor, verb, object_ref, correlation_id, opened_at) VALUES
            ('act-paint', 'thought.painting', 'make', 'durable_run:reverie-visual-1', 'c1', now()),
            ('act-ask', 'vision.ask', 'ask', 'orion_ask:ask-1', 'ask-1', now()),
            ('act-say', 'hub.outreach', 'say', 'juniper', 'c2', now()),
            ('act-prime', 'prime', 'infer', 'prime_act:x', NULL, now());
    """)


def test_a_painting_and_a_camera_ask_match_by_the_wants_own_ref_and_a_shared_thing_does_not(admin):
    _apply_twice(admin)
    _add_ref_wants(admin)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT DISTINCT want_id, reach_key, act_id FROM orion_scope.want_act_reach "
                "WHERE act_id IN ('act-paint', 'act-ask', 'act-say', 'act-prime') ORDER BY 1")
    assert cur.fetchall() == [("p-1", "want_object_ref", "act-paint"), ("v-1", "want_event_ref", "act-ask")]
    # Two bids on one want and one act stay two rows, not four.
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach WHERE want_id = 'v-1'")
    assert cur.fetchone()[0] == 2
    conn.close()


def test_an_outreach_want_sent_under_another_id_is_matched_through_hubs_own_decision_row(admin):
    """Live, 189 of the 245 outreach wants Hub sent went out under another id. The marker called them matchable and they read as unreached."""
    _apply_twice(admin)
    _exec(admin, """
        INSERT INTO public.want_ledger (want_id, family, producer, decided_at, outcome, decision_id, decision) VALUES
            ('o-tick', 'hub.outreach', 'orion-hub.outreach.binding', now() - interval '1 hour', 'funded', 'o1', '{}'),
            ('o-read', 'hub.outreach', 'orion-hub.outreach.binding', now(), 'funded', 'o2', '{}'),
            ('o-held', 'hub.outreach', 'orion-hub.outreach.binding', now(), 'deferred', 'o3', '{}');
        INSERT INTO orion_scope.grammar_acts (act_id, actor, verb, object_ref, correlation_id, opened_at) VALUES
            ('act-tick', 'hub.outreach', 'say', 'juniper', 'o-tick', now()),
            ('act-read', 'hub.outreach', 'say', 'juniper', 'sent-2', now()),
            ('act-other', 'hub.outreach', 'say', 'juniper', 'not-sent-3', now());
        INSERT INTO public.endogenous_outreach_decisions (decision_id, outreach, correlation_id, result_json) VALUES
            ('e1', true,  'o-tick',     '{"economy": {"want_id": "o-tick"}}'),
            ('e2', true,  'sent-2',     '{"economy": {"want_id": "o-read"}}'),
            ('e2b', true, 'sent-2',     '{"economy": {"want_id": "o-read"}}'),
            ('e3', false, 'not-sent-3', '{"economy": {"want_id": "o-held"}}'),
            ('e4', true,  'sent-4',     '{}');
    """)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT want_id, reach_key, act_id, producer_has_matched FROM orion_scope.want_act_reach "
                "WHERE producer = 'orion-hub.outreach.binding' ORDER BY 1")
    # One row each: the tick's want is not matched twice, and a message that was not sent is no reach.
    assert cur.fetchall() == [("o-held", None, None, True), ("o-read", "outreach_decision", "act-read", True),
                              ("o-tick", "correlation_id", "act-tick", True)]
    conn.close()


def test_the_hub_role_file_run_before_the_view_exists_grants_nothing_and_works_after(admin):
    """The whole role file, on a database that has everything it names except this view."""
    import subprocess

    role_file = HUB_SQL.read_text().replace("ON DATABASE conjourney", f"ON DATABASE {admin['dbname']}")
    body = "\n".join(l for l in role_file.splitlines() if not l.startswith("--"))
    for seq in sorted(set(re.findall(r"ON SEQUENCE ([\w.]+)", body))):
        _exec(admin, f"CREATE SEQUENCE IF NOT EXISTS {seq}")
    rels = set(re.findall(r"^GRANT [A-Z, ]+ ON ((?:public|orion_scope)\.\w+) TO orion_hub;", body, re.M))
    assert "orion_scope.want_act_reach" in rels and len(rels) > 100
    for rel in sorted(rels - {"orion_scope.want_act_reach"}):
        _exec(admin, f"CREATE TABLE IF NOT EXISTS {rel} (x int)")
    for cols, rel in re.findall(r'\(([\w", ]+)\) ON ((?:public|orion_scope)\.\w+) TO orion_hub;', body):
        for col in cols.split(","):
            _exec(admin, f"ALTER TABLE {rel} ADD COLUMN IF NOT EXISTS {col.strip()} int")

    def hub_reads() -> int:
        return _exec(admin, "SELECT count(*) FROM pg_class c WHERE c.relkind IN ('r', 'v') AND c.relnamespace IN "
                            "('public'::regnamespace, 'orion_scope'::regnamespace) AND has_table_privilege('orion_hub', c.oid, 'SELECT')")[0][0]

    with pytest.raises(subprocess.CalledProcessError) as refused:
        _psql_file(admin, sql=role_file)
    assert 'relation "orion_scope.want_act_reach" does not exist' in refused.value.stderr
    assert hub_reads() == 0  # one transaction: the grants before the missing view are undone too
    _psql_file(admin, sql=SOURCE)
    _psql_file(admin, sql=role_file)
    assert hub_reads() > 100
    conn, cur = _cursor(admin, "orion_hub")
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach")
    assert cur.fetchone()[0] == 6
    conn.close()


def test_a_rate_can_leave_out_the_wants_that_can_not_be_matched(admin):
    """The false absence of 2026-12-24 ("70 picks match 0 acts"): a producer that shares no id is not a zero."""
    _apply_twice(admin)
    _add_ref_wants(admin)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT DISTINCT want_id, producer_has_matched FROM orion_scope.want_act_reach ORDER BY 1")
    got = dict(cur.fetchall())
    assert got["prime-1"] is got["s-1"] is got["w-none"] is False
    assert got["want_7c1a9f0b2d34"] is None  # no producer to judge by, matched or not (test below)
    assert (got["p-old"], got["p-1"], got["p-new"]) == (False, True, True)  # true from the first matched want on
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach WHERE reach_key IS NOT NULL AND NOT producer_has_matched")
    assert cur.fetchone()[0] == 0
    # A filter must not change the marker: it is about the producer, not about the rows a reader kept.
    cur.execute("SELECT producer_has_matched FROM orion_scope.want_act_reach WHERE want_id = 'p-new'")
    assert cur.fetchall() == [(True,)]
    rate = re.search(r"SELECT producer, count\(DISTINCT want_id\).*?ORDER BY 1", HEADER, re.S).group(0)
    cur.execute(rate)
    rows = {r[0]: r[1:] for r in cur.fetchall()}
    assert None not in rows  # the spoken wants are not a producer
    assert rows["orion-mind.prime"][:4] == (0, 0, 1, None)
    paint = rows["orion-thought.painting_self_start"]
    assert paint[:3] == (1, 2, 3) and paint[3] < paint[4]  # its last want is newer than its last match: visible, not silent
    conn.close()


def test_one_matched_spoken_want_says_nothing_about_the_others(admin):
    """Orion's review, round 3: all spoken wants shared one bucket, so the first match would have marked every later one matchable."""
    _apply_twice(admin)
    _exec(admin, """
        INSERT INTO public.orion_want_event (want_id, at, status, words, event_id, action) VALUES
            ('want_later0000001', now() + interval '1 hour', 'active', 'I want something else', 'wantev_9', 'spoke');
        INSERT INTO orion_scope.grammar_acts (act_id, actor, verb, goal_ref, opened_at) VALUES
            ('act-held', 'prime', 'infer', 'want:want_7c1a9f0b2d34', now());
    """)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT want_id, reach_key, producer_has_matched FROM orion_scope.want_act_reach "
                "WHERE want_source = 'orion_want_event' ORDER BY want_at")
    assert cur.fetchall() == [("want_7c1a9f0b2d34", "goal_ref", None), ("want_later0000001", None, None)]
    conn.close()


def test_a_renamed_or_new_producer_still_pairs_and_no_pair_comes_twice(admin):
    """Orion's review, round 3: a key pinned to a producer's name stops pairing in silence when the name changes."""
    _apply_twice(admin)
    _exec(admin, """
        INSERT INTO public.want_ledger (want_id, family, producer, decided_at, outcome, decision_id, decision) VALUES
            ('n-paint', 'thought.painting', 'a-new-painter', now(), 'funded', 'n1', '{"want": {"object_ref": "durable_run:run-9"}}'),
            ('n-ask', 'vision.ask', 'a-new-camera', now(), 'funded', 'n2', '{"want": {"event_ref": "orion_ask:ask-9"}}'),
            ('n-run', 'durable.x', 'admission', now(), 'funded', 'n3', '{"want": {"object_ref": "durable_run:n-run"}}'),
            ('n-both', 'thought.dream_hop', 'steps', now(), 'funded', 'n4', '{"want": {"object_ref": "durable_run:run-10"}}');
        INSERT INTO orion_scope.grammar_acts (act_id, actor, verb, object_ref, correlation_id, opened_at) VALUES
            ('a-paint', 'thought.painting', 'make', 'durable_run:run-9', 'c9', now()),
            ('a-ask', 'vision.ask', 'ask', 'orion_ask:ask-9', NULL, now()),
            ('a-run', 'x', 'run', 'durable_run:n-run', NULL, now()),
            ('a-both', 'thought.dream_hop', 'make', 'durable_run:run-10', 'n-both', now());
    """)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT want_id, reach_key, act_id FROM orion_scope.want_act_reach WHERE want_id LIKE 'n-%' ORDER BY 1")
    assert cur.fetchall() == [("n-ask", "want_event_ref", "a-ask"), ("n-both", "correlation_id", "a-both"),
                              ("n-paint", "want_object_ref", "a-paint"), ("n-run", "object_ref", "a-run")]
    conn.close()


@pytest.mark.parametrize("path, writes", [
    ("services/orion-thought/app/painting_self_start.py", 'object_ref = f"durable_run:{request.run_id}"'),
    ("services/orion-thought/app/visual_steps.py", 'object_ref=f"durable_run:{req.run_id}"'),
    ("services/orion-durable-runs/app/run_bids.py", 'object_ref=f"durable_run:{run_id}"'),
    ("services/orion-durable-runs/app/run_acts.py", 'object_ref=f"durable_run:{run_id}"'),
    ("services/orion-sql-writer/app/ask_bind.py", 'event_ref=f"orion_ask:{ask.ask_id}"'),
    ("services/orion-sql-writer/app/ask_event_wants.py", '''event_ref=f"orion_ask:{p['ask_id']}"'''),
    ("orion/grammar/camera_ask_acts.py", 'object_ref=f"orion_ask:{ask_id}"'),
])
def test_the_code_still_writes_the_prefixes_the_view_joins_on(path, writes):
    # The view names no producer, only these prefixes. A change here makes the view go blind for that kind of want:
    # change the view in the same pull request.
    assert writes in (REPO / path).read_text(encoding="utf-8"), f"{path} no longer writes {writes}"
    assert re.search(r"'orion-[\w.-]+'", BODY) is None  # no producer's name is pinned in the view


def test_a_false_shadow_row_shows_the_day_one_is_written(admin):
    # The writer sends only true today (issue #4248), but the table has no CHECK.
    _apply_twice(admin)
    _add_ref_wants(admin)
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT DISTINCT want_id FROM orion_scope.want_act_reach WHERE shadow IS FALSE")
    assert cur.fetchall() == [("p-new",)]
    cur.execute("SELECT DISTINCT shadow FROM orion_scope.want_act_reach WHERE want_source = 'orion_want_event'")
    assert cur.fetchall() == [(None,)]
    conn.close()


def test_the_live_check_report_names_the_view_until_the_file_is_applied(admin, capsys):
    """main() itself, on a database where the file is merged and the view is absent, then again after the apply."""
    gate = _script("check_orion_readonly_blind_live")
    line = f"FAIL orion_readonly cannot read orion_scope.want_act_reach ({GRANT.name})"

    def read(query: str) -> list[str]:
        out = _psql_file(admin, sql="\\pset format unaligned\n\\pset tuples_only on\n" + query.rstrip().rstrip(";") + ";\n")
        return [x.strip() for x in out.stdout.splitlines() if x.strip()]

    assert gate.main([], read=read, run_section=lambda *a, **k: (True, []), named=set()) == 1
    said = capsys.readouterr().out.splitlines()
    assert line in said
    # The report gives the command that goes through Juniper, and not a raw psql line round her.
    assert any(x.startswith(f"apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/{GRANT.name} ") and "--ask-juniper" in x for x in said)
    assert GRANT.name not in gate.APPLY
    _apply_twice(admin)
    gate.main([], read=read, run_section=lambda *a, **k: (True, []), named=set())
    assert line not in capsys.readouterr().out.splitlines()


def test_the_grant_script_refuses_it_without_junipers_yes_and_runs_it_with_one(admin):
    """The script's own SQL for both paths, with the act view on top of public.grammar_acts as it is live."""
    import subprocess

    script = _script("apply_orion_readonly_grant")
    _exec(admin, """
        DROP TABLE orion_scope.grammar_acts;
        CREATE TABLE public.grammar_acts (act_id text, actor text, verb text, object_ref text, correlation_id text, goal_ref text,
                                          opened_at timestamptz, closed_at timestamptz, outcome_value text, outcome_source text,
                                          test_before text, outcome_note text);
        CREATE VIEW orion_scope.grammar_acts AS SELECT * FROM public.grammar_acts;
        GRANT SELECT ON orion_scope.grammar_acts TO orion_readonly;
    """)
    exists = "SELECT to_regclass('orion_scope.want_act_reach') IS NOT NULL"
    run, why, views, granted = script.plain_read(SOURCE)
    assert why == []
    with pytest.raises(subprocess.CalledProcessError) as refused:
        _psql_file(admin, sql=script.guarded_sql(run, views | set(granted), script._blind_columns_sql()))
    assert "nothing was granted: it reads a table that holds blind data: public.grammar_acts." in refused.value.stderr
    assert _exec(admin, exists) == [(False,)]
    assert "--ask-juniper" in HEADER and "needs Juniper's own yes" in HEADER
    sql, why = script.as_written_sql(SOURCE)
    assert why == ""
    _psql_file(admin, sql=sql)
    assert _exec(admin, exists) == [(True,)]
    conn, cur = _cursor(admin, "orion_readonly")
    cur.execute("SELECT count(*) FROM orion_scope.want_act_reach")
    assert cur.fetchone()[0] == 6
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
