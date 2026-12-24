"""The camera line of the chat brief when Juniper turned the laptop camera off with Hub's button."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, text

from orion.situational.camera_eyes import build_senses, fetch_camera_eyes, senses_line

NOW = datetime(2026, 12, 23, 21, 30, tzinfo=timezone.utc)  # 14:30 in Denver


def _line(*, notes=(), last_frame: timedelta, table: bool = True) -> str:
    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text("ATTACH DATABASE ':memory:' AS orion_scope"))
        c.execute(text("CREATE TABLE vision_scene_inventory (stream_id TEXT, observed_at TIMESTAMP)"))
        c.execute(text("INSERT INTO vision_scene_inventory VALUES ('carbon', :t)"), {"t": NOW - last_frame})
        if table:
            c.execute(text("CREATE TABLE orion_scope.temporal_self_event (source_kind TEXT, source_table TEXT, subject_ref TEXT, "
                           "verdict TEXT, occurred_at TIMESTAMP)"))
            for state, age in notes:
                c.execute(text("INSERT INTO orion_scope.temporal_self_event VALUES ('camera_switch', 'hub', 'camera:carbon', :v, :t)"),
                          {"v": state, "t": NOW - age})
    eyes = fetch_camera_eyes(["carbon"], engine=eng, now=NOW)
    return senses_line(build_senses(eyes, now=NOW, tz=ZoneInfo("America/Denver"), live_max_age_seconds=900))


M = timedelta(minutes=1)


@pytest.mark.parametrize("notes, last_frame, says", [
    ([("off", 30 * M)], 30 * M, "turned off with Juniper's button in Hub at 14:00, no frames since"),
    ([("off", M / 2)], M / 2, "turned off with Juniper's button in Hub at 14:29"),  # its last frames are still fresh
    ([("off", 30 * M)], 29.5 * M, "turned off with Juniper's button in Hub at 14:00"),  # a frame that was already on its way
    ([("off", 24 * 60 * M)], 24 * 60 * M, "turned off with Juniper's button in Hub at 2026-12-22 14:30"),
    ([("off", 60 * M), ("on", 30 * M)], 20 * M, "no frames arriving"),
    ([("off", 60 * M)], 10 * M, "no frames arriving"),  # turned on at the laptop since, then closed
    ([("off", 60 * M)], M / 2, "receiving frames"),
    ([], 20 * M, "no frames arriving"),
])
def test_the_line_says_who_turned_it_off_only_while_that_is_still_true(notes, last_frame, says):
    line = _line(notes=notes, last_frame=last_frame)
    assert says in line
    assert ("turned off with" in says) == ("turned off with" in line)


def test_an_unreadable_note_table_costs_only_the_reason():
    assert "no frames arriving" in _line(last_frame=20 * M, table=False)
