"""The Room line says who is there and on what ground, and leads with what they are doing (2026-12-23)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.situational import context as situation_mod
from orion.situational import perception_reader as reader
from orion.situational.context import build_situation_for_ctx, hub_settings_to_runtime_namespace
from orion.situational.perception_reader import PresenceResolution, StreetSummary
from orion.vision.room_visit import RoomVisit

COUNCIL = "A person wearing clothing is observed in the scene."
CAPTION = "The person in the image is wearing glasses and a jacket."


def visit(words="Juniper (from the face)", basis="face", several=False):
    return {"carbon": RoomVisit("carbon", None, words, basis, several)}


@pytest.fixture
def room(monkeypatch):
    situation_mod._SITUATION_CACHE.clear()
    asked = []

    async def _ask(_key, *, reason, ttl_seconds):
        asked.append(reason)
        return True

    monkeypatch.setattr(situation_mod, "try_claim_identity_ask", _ask)
    monkeypatch.setattr(situation_mod, "fetch_street_summary", lambda sid, *, tz_name: StreetSummary(sid, [], True))
    monkeypatch.setattr(situation_mod, "fetch_camera_eyes", lambda *a, **k: None)

    def run(*, visits=None, state="present", row_age=5, subject="unknown", caption_age=240, percept=None, uncertain=True):
        now = datetime.now(timezone.utc)
        asked.clear()
        presence = {"state": state, "since_sec": 2220.0, "subject": subject, "identity_confirmed": False,
                    "identity_uncertain": uncertain, "row_updated_at": now - timedelta(seconds=row_age)}
        monkeypatch.setattr(situation_mod, "fetch_presence_resolved",
                            lambda ids, *, max_age_seconds: PresenceResolution("carbon", presence, True))
        monkeypatch.setattr(situation_mod, "fetch_room_visits", lambda: visits or {})
        monkeypatch.setattr(situation_mod, "fetch_latest_percept", lambda **_: percept or {
            "scene_summary": COUNCIL, "observed_at": now - timedelta(seconds=30)})
        monkeypatch.setattr(situation_mod, "fetch_newest_caption", lambda s, *, fresh_sec: None if caption_age is None else {
            "scene_summary": f'Caption of one frame: "{CAPTION}"', "observed_at": now - timedelta(seconds=caption_age)})
        off = {f"ORION_SITUATION_{k}_ENABLED": False for k in ("WEATHER", "AFFECT", "CURIOSITY", "REVERIE", "CABINET")}
        ns = hub_settings_to_runtime_namespace(SimpleNamespace(**off))
        ns.orion_situation_runtime_enabled = False
        situation_mod._SITUATION_CACHE.clear()
        _b, frag = asyncio.run(build_situation_for_ctx({"session_id": "room"}, ns))
        text = str(frag.get("compact_text") or "")
        return next((ln for ln in text.splitlines() if "Room" in ln), ""), text, list(asked)

    yield run
    situation_mod._SITUATION_CACHE.clear()


def test_who_then_the_caption_then_its_age(room):
    line, text, asked = room(visits=visit())
    assert line == (f'- Room (seen 4 min ago): Juniper (from the face) has been in view for 37 minutes. '
                    f'Caption of one frame: "{CAPTION}"')
    assert "not live" in text and COUNCIL not in line
    assert asked == [] and "is that you" not in text     # a look that fits is not also a question


def test_probably_stays_a_guess_and_may_still_ask(room):
    line, _, asked = room(visits=visit("Juniper (probably)", "prior"))
    assert "Juniper (probably) has been in view" in line and asked == ["unmatched_face"]


def test_a_name_from_earlier_does_not_silence_an_unmatched_face_now(room):
    assert room(visits=visit("Juniper", "named"))[2] == ["unmatched_face"]
    assert room(visits=visit("Juniper", "named"), uncertain=False)[2] == []


def test_someone_unknown_and_no_visit_row(room):
    assert "Someone I don't know has been in view" in room(visits=visit("someone I don't know", None))[0]
    assert "Someone has been in view" in room(visits={})[0]
    line, _, asked = room(visits=visit("Juniper (from the face) and someone I don't know", "face", True))
    assert "and someone I don't know have been in view" in line and asked == ["unmatched_face"]


def test_a_live_face_match_still_speaks_first(room):
    assert "Juniper has been in view for 37 minutes (matched by face)" in room(visits=visit(), subject="juniper")[0]


def test_a_dark_camera_names_nobody_whatever_the_visit_row_says(room):
    line, text, asked = room(visits=visit(), row_age=3600)
    assert "Juniper" not in line and "in view" not in line and CAPTION not in line
    assert asked == ["no_visual_confirmation"]


def test_an_empty_room_or_no_caption_keeps_the_room_scene(room):
    assert COUNCIL in room(state="absent", uncertain=False)[0]
    assert COUNCIL in room(visits=visit(), caption_age=None)[0]


def test_a_named_scene_still_goes_first(room):
    now = datetime.now(timezone.utc)
    line = room(visits=visit(), percept={"scene_summary": "just now: a desk with a lamp", "observed_at": now, "named_scene": True})[0]
    assert "a desk with a lamp" in line and CAPTION not in line


class _Rows:
    def __init__(self, rows=None, boom=False):
        self.rows, self.boom, self.args = rows or [], boom, None

    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, _stmt, args=None):
        if self.boom:
            raise RuntimeError("permission denied for table vision_office_session")
        self.args = args
        return SimpleNamespace(first=lambda: self.rows[0] if self.rows else None, __iter__=None) if args else \
            [SimpleNamespace(_mapping=r) for r in self.rows]


def test_readers_fail_open_and_a_missing_grant_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(reader, "_visits_read_warned", False)
    with caplog.at_level("WARNING"):
        assert reader.fetch_room_visits(engine=_Rows(boom=True)) == {}
        assert reader.fetch_room_visits(engine=_Rows(boom=True)) == {}
    assert sum("room_visits_read_failed" in r.message for r in caplog.records) == 1
    assert reader.fetch_newest_caption("carbon", fresh_sec=900, engine=_Rows(boom=True)) is None
    assert reader.fetch_newest_caption("", fresh_sec=900, engine=_Rows()) is None


def test_the_caption_is_bounded_and_dated():
    t = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
    got = reader.fetch_newest_caption("carbon", fresh_sec=900, now=t, engine=_Rows([("word " * 200, t)]))
    assert got["observed_at"] == t and len(got["scene_summary"]) < reader.CAPTION_MAX_CHARS + 40
