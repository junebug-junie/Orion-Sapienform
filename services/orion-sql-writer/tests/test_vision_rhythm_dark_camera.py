"""Nobody is ever "expected" at the laptop: closed must not read as "no match for Juniper yet today"."""

from datetime import datetime, timezone
from types import SimpleNamespace

from app.vision_rhythm import RhythmConfig, _load_subjects


def test_the_laptop_never_becomes_a_rhythm_subject():
    people = [("a", "carbon", "person", "Juniper"), ("b", "cam0", "person", "Juniper")]

    class Conn:
        def execute(self, stmt, _params):
            rows = people if "FROM vision_individual " in str(stmt) else []
            return SimpleNamespace(fetchall=lambda: rows)

    got = _load_subjects(Conn(), datetime.now(timezone.utc), RhythmConfig(labels=()))
    assert [s.stream_id for s in got] == ["cam0"]
