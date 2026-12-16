"""The sentinel's SQL on a real Postgres (issue #5157, task C2). Needs ORION_SCOUT_TEST_DSN, an empty throwaway database."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from app.scouts.reads import ChronicleReader

DSN = os.environ.get("ORION_SCOUT_TEST_DSN")
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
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
        yield ChronicleReader(DSN)
        c.execute("DROP TABLE orion_scope.temporal_self_event")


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


def test_the_reader_cannot_write(reader):
    import psycopg

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        reader.query("CREATE TABLE orion_scope.x (a int)")
