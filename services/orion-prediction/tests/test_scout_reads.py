"""The sentinel's SQL on a real Postgres (issue #5157, tasks C2 and C4). Needs ORION_SCOUT_TEST_DSN, an empty throwaway database."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from app.scouts.reads import ChronicleReader

DSN = os.environ.get("ORION_SCOUT_TEST_DSN")
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
FOCUS = "11111111-1111-1111-1111-111111111111"
pytestmark = pytest.mark.skipif(not DSN, reason="set ORION_SCOUT_TEST_DSN to a throwaway Postgres")


@pytest.fixture
def reader():
    import psycopg

    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        c.execute("CREATE SCHEMA IF NOT EXISTS orion_scope")
        c.execute("DROP TABLE IF EXISTS orion_scope.temporal_self_event")
        c.execute("CREATE TABLE orion_scope.temporal_self_event (event_id text, occurred_at timestamptz, ingested_at timestamptz, "
                  "source_kind text, source_table text, source_ref text, correlation_id text, related_refs text[], payload_json jsonb)")
        c.execute("GRANT USAGE ON SCHEMA orion_scope TO orion_readonly")
        c.execute("GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly")
        # 60 days of 4 rows an hour, 14 hours late; one row in 40 far later than that. The kind 'old' stopped 40 days ago.
        for kind, stop in (("late", 0), ("old", 40)):
            c.execute("INSERT INTO orion_scope.temporal_self_event SELECT %s || n, at, at + CASE WHEN n %% 40 = 0 THEN interval '3 days' "
                      "ELSE interval '14 hours' END, %s, 'src', n::text, NULL, '{}', '{}' FROM (SELECT n, %s::timestamptz - "
                      "n * interval '15 minutes' AS at FROM generate_series(%s, 60 * 96) n) s WHERE at + interval '14 hours' <= %s",
                      (kind, kind, NOW, stop * 96 + 1, NOW))
        c.execute("DROP TABLE IF EXISTS orion_scope.grammar_acts, public.curiosity_focus_request")
        c.execute("CREATE TABLE orion_scope.grammar_acts (act_id text, actor text, verb text, object_ref text, opened_at timestamptz, "
                  "closed_at timestamptz, test_before text)")
        c.execute("CREATE TABLE public.curiosity_focus_request (focus_id uuid, origin text, offered_at timestamptz, "
                  "outcome_stamped_at timestamptz, offered_run_id text)")
        c.execute("GRANT SELECT ON orion_scope.grammar_acts, public.curiosity_focus_request TO orion_readonly")
        c.execute("INSERT INTO orion_scope.grammar_acts VALUES "
                  "('ask', 'prime', 'ask', 'curiosity_focus:' || %(f)s, %(t)s, NULL, 'holdback:treated'), "
                  "('held', 'prime', 'ask', 'curiosity_focus:x', %(t)s, NULL, 'holdback:control'), "
                  "('took', 'prime', 'make', 'intention:c1', %(t)s, %(t)s, NULL), "
                  "('letter', 'prime', 'make', 'orion_day_letter:2026-12-16', %(t)s, NULL, NULL), "
                  "('thought', 'prime', 'infer', 'prime_thought:1', %(t)s, NULL, NULL), "
                  "('run', 'durable.curiosity_investigate', 'infer', 'durable_run:500', %(t)s, NULL, NULL)",
                  {"f": FOCUS, "t": NOW - 2 * H})
        c.execute("INSERT INTO public.curiosity_focus_request VALUES (%s, 'self', %s, NULL, 'run7'), (%s, 'juniper', %s, NULL, 'run8')",
                  (FOCUS, NOW, FOCUS.replace("1", "2"), NOW - H))
        yield ChronicleReader(DSN)
        c.execute("DROP TABLE orion_scope.temporal_self_event, orion_scope.grammar_acts, public.curiosity_focus_request")


def test_late_rows_are_left_out_of_the_history_and_of_the_window_alike(reader):
    h = reader.history("late", NOW)
    assert h.lag_s == 14 * 3600 and h.window_end == NOW - 14 * H and h.source_table == "src"
    assert (h.counts[:6] == 0).all() and h.last < h.window_start               # the window is not read with the history
    assert set(h.counts[7:600]) <= {3, 4}                                       # one hour in ten lacks its late row
    rows = reader.window(h)
    assert 22 <= len(rows) <= 24 and all(h.window_start <= r["occurred_at"] < h.window_end for r in rows)
    assert all(int(r["source_ref"]) % 40 for r in rows)


def test_a_kind_that_stopped_40_days_ago_is_still_on_the_list(reader):
    kinds, oldest = reader.kinds()
    assert kinds == {"late", "old"} and oldest == NOW - timedelta(days=60)
    h = reader.history("old", NOW)
    assert (h.window_end - h.last).days == 39


def test_the_sentinels_never_watch_their_own_findings(reader):
    import psycopg

    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute("INSERT INTO orion_scope.temporal_self_event SELECT 'x' || event_id, occurred_at, ingested_at, 'exploration_finding', "
                  "'exploration_finding', source_ref, NULL, '{}', '{}' FROM orion_scope.temporal_self_event WHERE source_kind = 'late'")
    try:
        assert reader.kinds()[0] == {"late", "old"}
    finally:
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute("DELETE FROM orion_scope.temporal_self_event WHERE source_kind = 'exploration_finding'")


def test_the_reader_cannot_write(reader):
    import psycopg

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        reader.query("CREATE TABLE orion_scope.x (a int)")


def test_only_particular_acts_are_read_and_never_a_held_back_one(reader):
    """A thought, the scheduled letter and a routine run are habits, so they are not separate causes."""
    acts = reader.acts(NOW - 6 * H, NOW)
    assert [(a["id"], a["offered_run_id"]) for a in acts] == [("ask", "run7"), ("took", None),
                                                              (f"curiosity_focus:{FOCUS.replace('1', '2')}", "run8")]
    assert acts[0]["focus_found"] and not acts[1]["focus_found"]
    assert {a["id"] for a in reader.acts(NOW - H, NOW)} == {"ask", acts[2]["id"]}          # 'took' closed before that


def test_which_rows_name_the_work_behind_them(reader):
    rows = {int(r["source_ref"]): r for r in reader.window(reader.history("old", NOW))} or {}
    assert not rows and reader.named_kinds(NOW - timedelta(days=60)) == set()
    late = reader.naming(["500"], NOW - timedelta(days=60))
    assert late and all(r["source_ref"] == "500" for r in late)
    h = reader.history("late", NOW)
    assert not any(r["names_work"] for r in reader.window(h))
