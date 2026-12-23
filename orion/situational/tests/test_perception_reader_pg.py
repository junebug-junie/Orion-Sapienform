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
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

from orion.schemas.vision import NamedSceneEntitiesV1
from orion.situational import perception_reader

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="disposable ORION_TEST_PG_URI required")

NOW = datetime.now(timezone.utc)


def _live_shaped_ddl() -> str:
    """All 11 live columns: the repo's one copy of live source-table types (same as live on 2026-12-15)."""
    path = Path(__file__).resolve().parents[3] / "services/orion-durable-runs/evals/fixtures/temporal_self_source_tables.sql"
    found = re.search(r"^CREATE TABLE IF NOT EXISTS vision_events\s*\(.*?\);", path.read_text(), re.M | re.S)
    assert found, f"no vision_events table in {path}: these tests need its live column types"
    return found.group(0)


@pytest.fixture
def engine(monkeypatch):
    schema = f"t_{uuid4().hex[:12]}"
    admin = create_engine(DSN)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    eng = create_engine(DSN, connect_args={"options": f"-c search_path={schema}"})
    with eng.begin() as conn:
        conn.execute(text(_live_shaped_ddl()))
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
            text("INSERT INTO vision_events (event_id, event_type, narrative, entities, stream_id, created_at) "
                 "VALUES (:i, :t, :n, CAST(:e AS jsonb), :s, :c)"),
            {"i": uuid4().hex, "t": event_type, "n": narrative, "e": json.dumps(entities),
             "s": stream_id, "c": NOW - timedelta(minutes=minutes_ago)})


def _scene_entities(*, grounded):
    """What orion-vision-council's look_executor stores: this schema, dumped the same way."""
    return NamedSceneEntitiesV1(
        arrival_event_id="a", act_id="b", still_id="c", grounded=grounded,
        grounding_reason='the caption said "grounded": true', observed_at=NOW,
    ).model_dump(mode="json")


def _read():
    return perception_reader.fetch_latest_percept(stream_ids=["carbon", "cam0"])


def test_room_percept_is_read_when_there_is_no_named_scene(engine, caplog):
    _add(engine, "visual_observation", "A desk and a chair.", ["desk", "chair"], minutes_ago=2)
    got = _read()
    assert got is not None and got["scene_summary"] == "A desk and a chair."
    assert "read_failed" not in caplog.text


def test_grounded_named_scene_wins_over_a_newer_room_percept(engine):
    _add(engine, "named_scene", "Someone sat down.", _scene_entities(grounded=True), minutes_ago=5)
    _add(engine, "visual_observation", "A desk and a chair.", ["desk", "chair"], minutes_ago=1)
    got = _read()
    assert got["named_scene"] is True
    assert got["scene_summary"].endswith("min ago: Someone sat down.")


@pytest.mark.parametrize(
    "grounded, minutes_ago, stream_id",
    [(False, 5, "cam0"), (True, 45, "cam0"), (True, 20, "cam0"), (True, 5, "walkway")],
    ids=["not_grounded", "too_old", "older_than_the_callers_gate", "other_camera"],
)
def test_named_scene_that_does_not_count_is_passed_over(engine, grounded, minutes_ago, stream_id):
    _add(engine, "named_scene", "Nope.", _scene_entities(grounded=grounded), minutes_ago=minutes_ago, stream_id=stream_id)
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


@pytest.mark.parametrize("event_type", ["named_scene", "camera_caption", "expected_absent"])
def test_a_newer_row_that_is_not_a_room_percept_never_reaches_the_room_line(engine, event_type):
    # An ungrounded named scene was refused by the first query and then shown by the second.
    _add(engine, event_type, "Nope.", _scene_entities(grounded=False), minutes_ago=0)
    _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=3)
    assert _read()["scene_summary"] == "A desk and a chair."


@pytest.mark.parametrize(
    "scene_minutes_ago, expected",
    [(3, "A desk and a chair."), (20, "A person was detected on camera."), (None, "A person was detected on camera.")],
    ids=["fresh_scene_wins", "stale_scene_loses", "no_scene"],
)
def test_a_bare_person_detection_never_hides_a_fresh_scene(engine, scene_minutes_ago, expected):
    if scene_minutes_ago is not None:
        _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=scene_minutes_ago)
    _add(engine, "person_presence", "A person was detected on camera.", ["person"], minutes_ago=1)
    assert _read()["scene_summary"] == expected


def test_a_stale_scene_is_still_returned_for_the_caller_to_refuse(engine):
    _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=40)
    assert _read()["scene_summary"] == "A desk and a chair."


def test_a_connection_lost_in_the_named_scene_read_still_gives_the_room_percept(engine, monkeypatch):
    _add(engine, "visual_observation", "A desk and a chair.", ["desk"], minutes_ago=1)
    killed = text("SELECT pg_terminate_backend(pg_backend_pid()) WHERE :stream_ids IS NOT NULL "
                  "AND now() > :min_created_at")
    monkeypatch.setattr(perception_reader, "_named_scene_stmt", lambda: killed)
    got = _read()
    assert got is not None and got["scene_summary"] == "A desk and a chair."


def _visits_table(engine):
    path = Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_vision_office_session_v1.sql"
    found = re.search(r"CREATE TABLE IF NOT EXISTS (public\.)?vision_office_session\s*\(.*?\n\);", path.read_text(), re.S)
    assert found, f"no vision_office_session table in {path}"
    with engine.begin() as conn:
        conn.execute(text(found.group(0).replace("public.", "").replace(":", "\\:")))


def test_the_open_visit_says_who_and_a_missing_table_says_nothing(engine):
    assert perception_reader.fetch_room_visits() == {}
    _visits_table(engine)
    who = {"people": [{"name": "Juniper", "basis": "face"}], "unknown": 0, "prior_dominant": "juniper",
           "face": {"last_at": str(NOW)}}
    with engine.begin() as conn:
        for sid, stream, ended in (("a", "carbon", None), ("b", "cam0", NOW)):
            conn.execute(text(
                "INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at, ended_at, who, "
                "updated_at) VALUES (:i, :s, 'open', :t, :t, :e, CAST(:w AS jsonb), :t)"),
                {"i": sid, "s": stream, "t": NOW, "e": ended, "w": json.dumps(who)})
    got = perception_reader.fetch_room_visits()
    assert list(got) == ["carbon"] and got["carbon"].words == "Juniper (from the face)" and got["carbon"].started_at == NOW


def test_the_newest_caption_of_that_camera_only_and_only_a_recent_one(engine):
    _add(engine, "visual_observation", "A person wearing clothing is observed.", ["person"], minutes_ago=1, stream_id="carbon")
    _add(engine, "camera_caption", "typing at a desk", [], minutes_ago=4, stream_id="carbon")
    _add(engine, "camera_caption", "reading", [], minutes_ago=9, stream_id="carbon")
    _add(engine, "camera_caption", "opening a box", [], minutes_ago=2, stream_id="cam0")
    got = perception_reader.fetch_newest_caption("carbon", fresh_sec=900)
    assert got["scene_summary"] == 'Caption of one frame: "typing at a desk"'
    assert got["observed_at"] == NOW - timedelta(minutes=4)
    assert perception_reader.fetch_newest_caption("carbon", fresh_sec=60) is None
