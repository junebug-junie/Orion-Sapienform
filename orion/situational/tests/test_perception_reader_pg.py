"""The room scene read against a real Postgres (issue #4901).

`vision_events.entities` is jsonb live. The SQLite tests cannot see that
Postgres has no LIKE for jsonb, or that one failed statement blocks every later
one in the same transaction.

Set ORION_TEST_PG_URI to a disposable database (CI provides one). Each test
makes its own schema and drops it.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

from orion.situational import perception_reader

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="disposable ORION_TEST_PG_URI required")

NOW = datetime.now(timezone.utc)


@pytest.fixture
def engine(monkeypatch):
    schema = f"t_{uuid4().hex[:12]}"
    admin = create_engine(DSN)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    eng = create_engine(DSN, connect_args={"options": f"-c search_path={schema}"})
    with eng.begin() as conn:
        # The columns this read uses, with their live types (2026-12-15).
        conn.execute(text(
            "CREATE TABLE vision_events (event_id varchar PRIMARY KEY, event_type varchar, narrative text, "
            "entities jsonb, stream_id text, created_at timestamptz)"))
    monkeypatch.setattr(perception_reader, "_get_engine", lambda: eng)
    monkeypatch.delenv("ORION_NAMED_SCENE_MAX_AGE_SEC", raising=False)
    yield eng
    eng.dispose()
    with admin.begin() as conn:
        conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    admin.dispose()


def _add(engine, event_type, narrative, entities, *, minutes_ago, stream_id="cam0"):
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO vision_events VALUES (:i, :t, :n, CAST(:e AS jsonb), :s, :c)"),
            {"i": uuid4().hex, "t": event_type, "n": narrative, "e": json.dumps(entities),
             "s": stream_id, "c": NOW - timedelta(minutes=minutes_ago)})


def _read():
    return perception_reader.fetch_latest_percept(stream_ids=["carbon", "cam0"])


def test_room_percept_is_read_when_there_is_no_named_scene(engine, caplog):
    _add(engine, "visual_observation", "A desk and a chair.", ["desk", "chair"], minutes_ago=2)
    got = _read()
    assert got is not None and got["scene_summary"] == "A desk and a chair."
    assert "read_failed" not in caplog.text


def test_grounded_named_scene_wins_over_a_newer_room_percept(engine):
    _add(engine, "named_scene", "Someone sat down.", {"grounded": True, "act_id": "a"}, minutes_ago=5)
    _add(engine, "visual_observation", "A desk and a chair.", ["desk", "chair"], minutes_ago=1)
    got = _read()
    assert got["named_scene"] is True
    assert got["scene_summary"].endswith("min ago: Someone sat down.")


@pytest.mark.parametrize(
    "grounded, minutes_ago, stream_id",
    [(False, 5, "cam0"), (True, 45, "cam0"), (True, 5, "walkway")],
    ids=["not_grounded", "too_old", "other_camera"],
)
def test_named_scene_that_does_not_count_is_passed_over(engine, grounded, minutes_ago, stream_id):
    _add(engine, "named_scene", "Nope.", {"grounded": grounded}, minutes_ago=minutes_ago, stream_id=stream_id)
    _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=1)
    got = _read()
    assert "named_scene" not in got
    assert got["scene_summary"] == "A desk and a chair."


def test_no_room_cameras_configured_still_reads_legacy_rows(engine):
    # The placeholder id used to hold a NUL byte, which psycopg2 refuses.
    _add(engine, "visual_observation", "Legacy room.", [], minutes_ago=1, stream_id=None)
    _add(engine, "visual_observation", "A desk.", ["desk"], minutes_ago=0)
    got = perception_reader.fetch_latest_percept(stream_ids=[], legacy_cutoff=NOW)
    assert got is not None and got["scene_summary"] == "Legacy room."


def test_a_failed_named_scene_read_does_not_cost_the_room_percept(engine, monkeypatch, caplog):
    _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=1)
    broken = text("SELECT narrative FROM vision_events WHERE entities LIKE '%x%' AND :stream_ids IS NOT NULL "
                  "AND created_at > :min_created_at")
    monkeypatch.setattr(perception_reader, "_named_scene_stmt", lambda: broken)
    got = _read()
    assert "situation_named_scene_read_failed" in caplog.text
    assert got is not None and got["scene_summary"] == "A desk and a chair."
