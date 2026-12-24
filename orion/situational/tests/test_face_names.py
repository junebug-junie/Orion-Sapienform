from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from orion.situational import face_names as fn

TZ = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)   # 7 pm on the 24th in Denver


def test_names_say_where_when_and_how():
    rows = [{"person_label": "Rowan", "stream_id": "walkway", "top_clue": "face", "ended_at": NOW - timedelta(minutes=20)},
            {"person_label": "Ash", "stream_id": "carbon", "top_clue": "face_enlarged", "ended_at": NOW - timedelta(minutes=2)}]
    assert fn.names_line(rows, NOW, TZ) == (
        "People your cameras knew by their face: Ash at the laptop, last seen 6:58 pm (from a small face); "
        "Rowan on the walkway, last seen 6:40 pm (from the face).")
    assert fn.names_line([], NOW, TZ) is None


def test_a_correction_says_what_was_told_and_what_is_true_and_counts_the_rest():
    row = {"said_label": "Rowan", "true_label": "Ash", "stream_id": "doorbell", "seen_at": NOW - timedelta(days=3)}
    line = fn.corrections_line([row, {**row, "true_label": None}] + [row] * 4, NOW, TZ)
    assert "at 7:00 pm on December 21 at the door your cameras took somebody for Rowan. Juniper says it was Ash" in line
    assert "Juniper says it was somebody else" in line and "and 3 more" in line


class _Conn:
    def __init__(self, fail): self.fail = fail
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, *a):
        if self.fail:
            raise RuntimeError("no grant")
        return []


class _Engine:
    def __init__(self, fail=False): self.fail = fail
    def connect(self): return _Conn(self.fail)


def test_a_failed_read_is_not_a_quiet_one():
    assert fn.fetch_face_names(None, now=NOW, tz=TZ).status == "unread"
    assert fn.fetch_face_names(_Engine(fail=True), now=NOW, tz=TZ) == fn.FaceNames((), "unread")
    assert fn.fetch_face_names(_Engine(), now=NOW, tz=TZ) == fn.FaceNames((), "quiet")


def test_a_silent_camera_and_a_name_never_told_stay_out_of_the_query():
    assert "NOT b.shadow" in str(fn.NAMES_SQL) and "revoked_at IS NULL" in str(fn.NAMES_SQL)
    assert "vision_name_correction" in str(fn.NAMES_SQL)      # behaviour: test_vision_belief.py, on real Postgres
    assert "was_told" in str(fn.CORRECTIONS_SQL) and "withdrawn_at IS NULL" in str(fn.CORRECTIONS_SQL)
