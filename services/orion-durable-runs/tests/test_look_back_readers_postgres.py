"""Who reads the covered views, each with its own query, on a real Postgres with one act of each family open for a look-back.

A covered act must not count as a miss, turn a card red or grey, or move a count. The readers here are the ones that go through
``orion_scope`` or Orion's read-only login. The ones that read the raw tables never see the cover.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("psycopg")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from app import look_back_marks as marks  # noqa: E402
from orion.sky_trail.db import render, wrap_json  # noqa: E402
from test_look_back_marks_postgres import ACTS, HIDE, NEW, OLD, OUTCOMES, RUNS, SELF_EVENT, USE  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
NOW = datetime.now(timezone.utc)
DAY = (NOW - timedelta(days=1)).date()
AT = NOW - timedelta(hours=5)
TABLES = ("look_back_open", "act_downstream_use", "grammar_acts", "curiosity_run_outcomes", "substrate_action_outcomes", "temporal_self_event",
          "experience_use", "cockpit_turn_sighting", "curiosity_focus_request", "act_links", "temporal_self_arc")
#: (id, actor, verb, signal, source, value, held). One open act of each family, and a second one beside it that stays as it is.
SEEN = [("say", "hub.outreach", "say", "juniper_replied", "resolver", 1.0), ("say2", "hub.outreach", "say", "juniper_replied", "resolver", 1.0),
        ("paint", "thought.painting", "make", "output_used", "resolver", 1.0), ("paint2", "thought.painting", "make", "output_used", "expired", 0.0),
        ("run", "durable.curiosity_investigate", "infer", "output_used", "producer", 0.0),
        ("care", "prime", "predict", "node_pressure", "producer", 0.0), ("wake", "prime", "infer", "output_used", "producer", 1.0)]
OPEN = ["say", "paint", "run", "care"]


@pytest.fixture
def db():
    with psycopg.connect(DSN, autocommit=True, row_factory=dict_row, options="-c search_path=public") as conn:
        clean = ("DROP SCHEMA IF EXISTS orion_scope CASCADE;" + "".join(f"DROP TABLE IF EXISTS public.{t} CASCADE;" for t in TABLES))
        for role in ("orion_readonly", "orion_durable_runs", "orion_hub"):
            conn.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        conn.execute(clean)
        conn.execute(f"CREATE TABLE grammar_acts ({ACTS}); CREATE TABLE act_downstream_use ({USE}); CREATE TABLE curiosity_run_outcomes ({RUNS});"
                     f"CREATE TABLE substrate_action_outcomes ({OUTCOMES}); CREATE TABLE temporal_self_event ({SELF_EVENT});"
                     "CREATE TABLE experience_use (event_id text, citing_organ text, citing_ref text, cited_at timestamptz, shown_id text);"
                     "CREATE TABLE cockpit_turn_sighting (correlation_id text, stage text, seq int, ts timestamptz, raw jsonb);"
                     "CREATE TABLE curiosity_focus_request (focus_id text, offered_run_id text, origin text, offered_at timestamptz, outcome_stamped_at timestamptz);"
                     "GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly, orion_hub")
        for i, (act, actor, verb, signal, source, value) in enumerate(SEEN, 1):
            conn.execute("INSERT INTO grammar_acts (act_id, actor, verb, signal_id, object_ref, outcome_value, predicted, surprise_nats, surprise_kind,"
                         " outcome_source, outcome_note, opened_at, closed_at, correlation_id, predicted_n) VALUES (%s,%s,%s,%s,%s,%s,.6,.4,'surprisal',%s,'n',%s,%s,%s,3)",
                         (act, actor, verb, signal, "durable_run:r1" if act == "run" else None, value, source, AT, AT, f"corr-{act}"))
            conn.execute("INSERT INTO act_downstream_use (act_id, actor, verb, used, link_status) VALUES (%s,%s,%s,true,'linked')", (act, actor, verb))
            conn.execute("INSERT INTO substrate_action_outcomes (id, dispatch_id, dispatch_kind, target_id, signal_id, direction, observed_at, claim_upheld,"
                         " prediction_error, surprise_nats, predicted_delta) VALUES (%s,%s,%s,'t',%s,'increase',%s,%s,.4,.4,.6)",
                         (i, act, f"act:{verb}", signal, AT, value >= 0.5))
            conn.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, correlation_id, label,"
                         " verdict, payload_json, ingested_at, salience, surprise_nats, related_refs) VALUES (%s,'d',%s,'action_outcome',"
                         "'substrate_action_outcomes',%s,%s,'l',%s,jsonb_build_object('act_id',%s::text,'surprise_nats',.4,'dispatch_kind','act:x'),%s,.5,.4,'{}')",
                         (f"action_outcome:{i}", AT, str(i), f"corr-{act}", f"claim_upheld={str(value >= 0.5).lower()}", act, AT))
        conn.execute("INSERT INTO curiosity_run_outcomes (run_id, completed_at, turn_ok, realized_nats, n_tested, n_moved, n_formed, per_prior)"
                     """ VALUES ('r1', %s, true, .3, 2, 1, 1, '[{"p": 1, "nats": 0.3}]')""", (AT,))
        conn.execute("INSERT INTO experience_use VALUES ('action_outcome:1', 'reverie', 'x:1', %s, 's')", (AT + timedelta(hours=1),))
        conn.execute("CREATE SCHEMA orion_scope; GRANT USAGE ON SCHEMA orion_scope TO orion_readonly, orion_hub")
        conn.execute(OLD), conn.execute(HIDE), conn.execute(NEW)
        conn.execute("CREATE VIEW orion_scope.cockpit_turn_sighting AS SELECT * FROM public.cockpit_turn_sighting")
        conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA orion_scope TO orion_readonly, orion_hub")
        conn.execute("REVOKE ALL ON public.temporal_self_event, public.substrate_action_outcomes FROM orion_readonly")
        yield conn
        conn.execute("RESET ROLE")
        conn.execute(clean)


def look(db):
    db.execute(marks.OPEN_SQL, {"ids": OPEN, "until": NOW + timedelta(hours=1)})


def orion(db, sql, params=None):
    """As Orion's read-only login reads."""
    with db.transaction():
        db.execute("SET LOCAL ROLE orion_readonly")
        db.execute("SET LOCAL search_path = orion_scope, public")
        return db.execute(sql, params).fetchall()


class Sky:
    """The card resolver's port, on Hub's role with the plain search path."""

    def __init__(self, db):
        self.db = db

    def query(self, sql, params=None):
        with self.db.transaction():
            self.db.execute("SET LOCAL ROLE orion_hub")
            return self.db.execute(wrap_json(render(sql, params)).encode()).fetchone()["rows"]


def test_the_counts_of_every_other_reader_are_the_same_with_acts_open(db, monkeypatch):
    from orion import act_consequence
    from orion.curiosity.self_showing_gather import PRIME_CONCERN_COUNTS_SQL
    from orion.dig import organs
    from orion.emergence import replay
    from orion.integration import coverage

    monkeypatch.setattr(act_consequence, "readers_live", lambda live=None: True)
    lo, hi = NOW - timedelta(days=2), NOW + timedelta(hours=1)
    concern = PRIME_CONCERN_COUNTS_SQL.replace("%", "%%").replace("$1", "%(lo)s::timestamptz").replace("$2", "%(hi)s::timestamptz").replace("$3", "604800")
    said = {}

    def capture(sql):
        rows = orion(db, sql) if "grammar_acts" in sql or "curiosity_run_outcomes" in sql else []
        said[" ".join(sql.split())[:60]] = sorted(rows, key=str)
        return []

    def everything():
        out = {}
        for day in (DAY, NOW.date()):
            sql = organs.queries(day)
            out.update({(day, k): orion(db, sql[k]) for k in ("kinds", "uses", "cites_made", "history", "acts", "prime_wakes")})
        bounds = {"lo": lo, "hi": hi}
        for name in ("RATE_KINDS_SQL", "RATE_USES_SQL", "RATE_CITES_MADE_SQL"):
            out[name] = orion(db, getattr(coverage, name), bounds)
        monkeypatch.setattr(replay, "_run_readonly_json", capture)
        monkeypatch.setattr(replay, "_fetch_bus_synapse", lambda *a: [])
        replay.build_replay_graph(days=7, falkor_host="", falkor_port=0, wiki_dir="/nonexistent")
        out["replay"] = dict(said)
        out["concerns"] = orion(db, concern, {"lo": lo, "hi": hi})
        return out

    before = everything()
    assert any(before[(d, "acts")] for d in (DAY, NOW.date())) and len(before["replay"]) >= 2
    look(db)
    assert everything() == {**before, "replay": {k: [{**r, **({"outcome_note": marks.NOTE_COVERED} if r.get("act_id") in ("say", "paint") else {})}
                                                    for r in v] for k, v in before["replay"].items()}}


def test_the_goodhart_watch_leaves_a_covered_act_out_and_says_so(db, monkeypatch):
    from orion import act_consequence
    from orion.dig import organs

    monkeypatch.setattr(act_consequence, "readers_live", lambda live=None: True)
    sql = organs.queries((NOW + timedelta(days=1)).date())["goodhart"]
    row = lambda: next(r for r in orion(db, sql) if r["pair"] == "say_juniper_replied")   # noqa: E731
    was = row()
    assert (was["recent_n"], was["recent_hit"], float(was["cite_recent"]), was["covered_n"]) == (2, 2, 0.5, 0)
    look(db)
    now = row()
    assert (now["recent_n"], now["recent_hit"], now["covered_n"]) == (1, 1, 3) and float(now["cite_recent"]) == 0.0    # paint2 alone
    line = act_consequence.goodhart_roundup_line([now], live=True)
    assert "1/1" in line and "3 acts are in neither number" in line
    assert "neither number" not in act_consequence.goodhart_roundup_line([was], live=True)


def test_no_sky_card_turns_red_or_grey_over_a_covered_act(db):
    from orion.sky_trail.hops import action_outcome_hop
    from orion.sky_trail.resolve import _Ctx, _organ_trouble

    ctx = lambda: _Ctx(Sky(db), {}, [], None, NOW.timestamp())     # noqa: E731
    status, _say, trail, gaps = _organ_trouble(["action_outcome"], ctx())
    assert status.severity == "amber" and len(trail) == 3 and not gaps       # run, care and paint2 did not hold
    look(db)
    status, _say, trail, gaps = _organ_trouble(["action_outcome"], ctx())
    assert status.severity == "amber" and [t.ref for t in trail] == ["experience:action_outcome:4"] and not gaps
    db.execute("DELETE FROM temporal_self_event WHERE event_id = 'action_outcome:4'")
    status, _say, _trail, gaps = _organ_trouble(["action_outcome"], ctx())
    assert status.severity == "normal" and not gaps                    # no word the card cannot sort
    ev = Sky(db).query("SELECT * FROM orion_scope.temporal_self_event WHERE event_id = 'action_outcome:6'")[0]
    got = action_outcome_hop(ev, Sky(db))
    assert "did not happen" not in str(got.detail) and got.row.fields["surprise_kind"] == "covered_while_looking_back"


def test_the_scouts_and_the_explorers_see_the_same_rows(db):
    reads = _constants(ROOT / "services/orion-prediction/app/scouts/reads.py")
    look_sql = _constants(ROOT / "services/orion-explorer/app/readers.py")
    lo, hi = NOW - timedelta(days=2), NOW + timedelta(hours=1)

    def everything():
        return [orion(db, reads["KINDS_SQL"]), orion(db, reads["LAG_SQL"], {"kind": "action_outcome", "before": hi}),
                orion(db, reads["HISTORY_SQL"], {"kind": "action_outcome", "start": hi, "end": hi, "lag_s": 60}),
                orion(db, reads["WINDOW_SQL"], {"kind": "action_outcome", "start": lo, "end": hi, "lag_s": 60, "limit": 50}),
                orion(db, reads["ACTS_SQL"], {"until": hi, "since": lo}), orion(db, reads["NAMING_SQL"], {"since": lo, "names": OPEN}),
                orion(db, reads["NAMED_KINDS_SQL"], {"since": lo}),
                *(orion(db, look_sql["EVENT_SQL"], {"ref": f"action_outcome:{i}"}) for i in range(1, 8)),
                *(orion(db, look_sql["ACT_SQL"], {"id": a}) for a in OPEN),
                orion(db, look_sql["SAME_RUN_SQL"], {"corr": "corr-say", "ref": "x", "no": [], "n": 5}), orion(db, look_sql["PROMISE_PACE_SQL"])]

    before = everything()
    assert before[0] and before[3] and before[7]
    look(db)
    assert everything() == before


def test_a_finding_bet_cannot_be_decided_by_a_covered_table():
    from orion.curiosity.finding_bet import SELF_GRADING_TABLES

    assert {"grammar_acts", "act_downstream_use", "curiosity_run_outcomes", "substrate_action_outcomes", "temporal_self_event"} <= SELF_GRADING_TABLES


def _constants(path):
    """The module's SQL texts, without importing a second service's ``app`` package."""
    import ast

    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
            try:
                out[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval"), dict(out))  # noqa: S307
            except NameError:
                continue
    return out
