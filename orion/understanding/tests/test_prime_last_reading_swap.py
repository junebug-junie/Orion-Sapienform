"""scripts/analysis/prime_last_reading_swap.py (PR #5924, Orion's second review, question 4)."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.prime.slots import waiting_lines
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import FrameInputs, frame_sections

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
HELD, WAITS, GONE = "a" * 16, "b" * 16, "c" * 16


def script():
    path = Path(__file__).resolve().parents[3] / "scripts/analysis/prime_last_reading_swap.py"
    spec = importlib.util.spec_from_file_location("prime_last_reading_swap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(reading: str) -> str:
    """As Prime reads it: the real sections."""
    held, waits = (PrimeConcernV1(concern_id=i, text="a thing", opened_at=NOW, last_evidence_at=NOW) for i in (HELD, WAITS))
    state = PrimeStateV1(concerns=[held], waiting=[waits], last_reading=reading)
    return "\n".join(frame_sections(state, FrameInputs(now=NOW, waiting=waiting_lines(state, NOW))))


def test_only_a_name_that_no_other_section_has_counts_as_lost():
    m = script()
    assert m.only_in_the_reading(frame(f"{HELD} and {WAITS} go on.\n\nI let {GONE} go.")) == ({HELD, WAITS, GONE}, {GONE})
    assert m.only_in_the_reading(frame("nothing by name")) == (set(), set())
    assert m.only_in_the_reading("YOUR CONCERNS:\n- x") is None
    assert "Names in all: 2; named nowhere else in the same frame: 1, in 1 frames" in m.text([frame(f"{HELD} {GONE}")])
    assert m.text([]).startswith("No frame")


def test_the_recording_gives_each_frame_once_and_nothing_older(tmp_path):
    m = script()
    path = tmp_path / "rec.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE bus_events (timestamp TEXT, channel TEXT, envelope_json TEXT)")

    def row(hours: float, channel: str, content: str):
        body = json.dumps({"payload": {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": content}]}})
        conn.execute("INSERT INTO bus_events VALUES (?, ?, ?)", ((NOW - timedelta(hours=hours)).isoformat(), channel, body))

    row(30, m.CHANNEL, frame("too old"))
    for _ in range(2000):
        row(29, "orion:other", "x")
    row(3, m.CHANNEL, frame("one"))
    row(3, m.CHANNEL, frame("one"))
    row(2, m.CHANNEL, "chat that quotes YOUR LAST READING")
    row(1, "orion:other", frame("not on this channel"))
    row(1, m.CHANNEL, frame("two"))
    conn.commit()
    got = list(m.frames(str(path), NOW - timedelta(hours=24), 60))
    assert ["two" in f for f in got] == [True, False] and "one" in got[1]


@pytest.mark.parametrize("day", [{"offered": 1, "unknown": 0}, {"offered": 0, "unknown": 2}])
def test_it_says_nothing_once_a_thought_was_offered_the_picture(monkeypatch, day):
    """Then only a held-back thought has a last reading, and the count would tell the group."""
    m = script()
    monkeypatch.setattr(m, "frames", lambda *a: pytest.fail("read the frames"))
    monkeypatch.setattr(m.prime_picture_holdback, "read_offered", lambda days: [{"offered": 0, "unknown": 0}, day])
    with pytest.raises(SystemExit, match="REFUSED"):
        m.main([])


def test_before_that_it_prints_the_count(monkeypatch, capsys):
    m = script()
    monkeypatch.setattr(m, "frames", lambda *a: [frame(f"{HELD} {GONE}")])
    monkeypatch.setattr(m.prime_picture_holdback, "read_offered", lambda days: [{"offered": 0, "unknown": 0}])
    assert m.main([]) == 0 and "named nowhere else in the same frame: 1" in capsys.readouterr().out
