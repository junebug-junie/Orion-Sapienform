"""The Room line says who is there and on what ground, and leads with what they are doing (2026-12-23)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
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


def visit(words="Juniper (from the face)", basis="face", several=False, held=False, near_tie=False):
    return {"carbon": RoomVisit("carbon", None, words, basis, several, held, "carbon-1@2026-12-23T19:00:00+00:00",
                                ("near_tie" if near_tie else "clear") if basis == "face" else "")}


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
        monkeypatch.setattr(situation_mod, "fetch_room_visits", lambda: visits)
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
    assert line == (f'- Room (seen 4 min ago): In view now: Juniper (from the face). Someone has been in view for 37 minutes. '
                    f'Caption of one frame: "{CAPTION}"')
    assert "not live" in text and COUNCIL not in line
    assert asked == [] and "is that you" not in text     # a look that fits is not also a question


def test_probably_stays_a_guess_and_may_still_ask(room):
    line, _, asked = room(visits=visit("Juniper (probably)", "prior"))
    assert "In view now: Juniper (probably). Someone has been" in line and asked == ["unmatched_face"]


def test_a_name_from_earlier_does_not_silence_an_unmatched_face_now(room):
    assert room(visits=visit("Juniper", "named"))[2] == ["unmatched_face"]
    assert room(visits=visit("Juniper", "named"), uncertain=False)[2] == []


def test_a_held_face_is_said_but_does_not_silence_an_unmatched_face_now(room):
    line, _, asked = room(visits=visit(held=True))
    assert "In view now: Juniper (from the face)." in line and asked == ["unmatched_face"]
    assert room(visits=visit(held=True), uncertain=False)[2] == []


def test_a_near_tie_is_said_but_never_silences_the_question(room):
    for uncertain in (True, False):          # one slot for both, or a flip between them asks twice in one pause
        line, text, asked = room(visits=visit(near_tie=True), uncertain=uncertain)
        assert "In view now: Juniper (from the face)." in line and asked == ["unmatched_face"]
        assert ("live face check did not recognize" in text) is uncertain
        assert "fits about as well" in text and "more than one person" not in text
        assert "does not settle who is there" in text            # and never "no confirmed identity read" beside that line
        assert "you have no confirmed" not in text and "not a name match" not in text
    assert "not a name match" in room(visits=visit("Juniper (probably)", "prior"))[1]


def test_the_question_names_only_the_reasons_this_turn_measured(room):
    base = visit()["carbon"]
    for change, said in ((dict(face_fit="unmeasured"), "no measure of how much better"), (dict(face_fit="near_tie"), "fits about as well"),
                         (dict(held=True, reading="fits score=0.58 lead=0.06 held"), "a few minutes ago"),
                         (dict(several=True, words="Juniper (from the face) and someone I don't know"), "more than one person was seen")):
        text = room(visits={"carbon": replace(base, **change)})[1]
        sentence = text.split("does not settle who is there")[1].split(" If it ")[0]
        reasons = sentence.strip(": .").split("; ")
        assert said in reasons[0] and reasons[1:] == ["the separate live face check did not recognize Juniper"], sentence


def test_one_pause_covers_every_way_of_asking_who_is_at_this_camera(room, monkeypatch):
    taken = set()

    async def slots(key, *, reason, ttl_seconds):
        fresh = (key, reason) not in taken
        taken.add((key, reason))
        return fresh

    monkeypatch.setattr(situation_mod, "try_claim_identity_ask", slots)
    assert "is it?" in room(visits=visit(near_tie=True), uncertain=False)[1]
    for kw in (dict(visits=visit("Juniper (probably)", "prior"), uncertain=False), dict(visits=visit(near_tie=True)),
               dict(visits=visit("someone I don't know", None))):
        text = room(**kw)[1]
        assert "is it?" not in text and "is that you" not in text
    assert "is that you" in room(visits=visit(), row_age=3600)[1]          # a dark camera is another question


def test_the_turn_keeps_which_reason_asked(room, monkeypatch):
    kept, fits = [], []
    real = situation_mod._resolve_presence_and_identity_ask

    async def spy(cfg, diagnostics, **kw):
        out = await real(cfg, diagnostics, **kw)
        kept.append(diagnostics.provider_status["perception_identity_ask"])
        fits.append(diagnostics.provider_status.get("perception_face_fit"))
        return out

    monkeypatch.setattr(situation_mod, "_resolve_presence_and_identity_ask", spy)
    room(visits=visit())
    room(visits=visit(near_tie=True))
    room(visits=visit(near_tie=True), uncertain=False)

    async def cooling(_key, *, reason, ttl_seconds):
        return False

    monkeypatch.setattr(situation_mod, "try_claim_identity_ask", cooling)
    room(visits=visit(near_tie=True))
    room(visits=visit("Juniper (probably)", "prior"))
    assert kept == ["none", "unmatched_face:asked", "identity_unread:asked", "unmatched_face:held_back", "unmatched_face:held_back"]
    assert fits == ["clear", "near_tie", "near_tie", "near_tie", None]


def test_after_they_left_nobody_is_said_to_be_the_one_who_left(room):
    line = room(visits=visit("Juniper (from the face) and someone I don't know", "face", True), state="recent")[0]
    assert "Someone stepped out of view 37 minutes ago. In the minutes before: Juniper (from the face) and someone I don't know." in line
    assert "know stepped out" not in line and "In view now" not in line


def test_a_cached_brief_does_not_keep_saying_who_is_there():
    gate = situation_mod._cached_percept_outlived_gate
    cfg = SimpleNamespace(perception_max_age_seconds=900, ambient_audio_stale_after_sec=900, office_sound_stale_after_sec=900)

    def brief(status):
        return SimpleNamespace(perception=SimpleNamespace(available=False, observation_age_seconds=None, cameras=[]),
                               cabinet=SimpleNamespace(sound_available=False), office_sound=None,
                               diagnostics=SimpleNamespace(provider_status=status))

    said = brief({"perception_who_row": "carbon-1@2026-12-23T19:00:00+00:00"})
    assert gate(said, 30, cfg) is False and gate(said, 61, cfg) is True
    assert gate(brief({}), 290, cfg) is False


def test_someone_unknown_and_no_visit_row(room):
    assert "In view now: someone I don't know. Someone has been" in room(visits=visit("someone I don't know", None))[0]
    for none in ({}, None):
        line = room(visits=none)[0]
        assert ": Someone has been in view" in line and "now:" not in line
    line, _, asked = room(visits=visit("Juniper (from the face) and someone I don't know", "face", True))
    assert "In view now: Juniper (from the face) and someone I don't know." in line and asked == ["unmatched_face"]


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
        assert reader.fetch_room_visits(engine=_Rows(boom=True)) is None
        assert reader.fetch_room_visits(engine=_Rows(boom=True)) is None
    assert reader.fetch_room_visits(engine=_Rows()) == {}
    assert sum("room_visits_read_failed" in r.message for r in caplog.records) == 1
    assert reader.fetch_newest_caption("carbon", fresh_sec=900, engine=_Rows(boom=True)) is None
    assert reader.fetch_newest_caption("", fresh_sec=900, engine=_Rows()) is None


def test_the_caption_is_bounded_and_dated():
    t = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
    got = reader.fetch_newest_caption("carbon", fresh_sec=900, now=t, engine=_Rows([("word " * 200, t)]))
    assert got["observed_at"] == t and len(got["scene_summary"]) < reader.CAPTION_MAX_CHARS + 40
    assert got["scene_summary"].endswith('word..."')            # cut between words
    got = reader.fetch_newest_caption("carbon", fresh_sec=900, now=t, engine=_Rows([('a sign that says "open"', t)]))
    assert got["scene_summary"] == "Caption of one frame: \"a sign that says 'open'\""


def test_the_camera_list_says_the_same_as_the_room_line():
    now = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
    seen = [{"individual_id": "p1", "kind": "person", "last_at": now, "guess": "Juniper"},
            {"individual_id": "d1", "kind": "dog", "last_at": now}]
    args = dict(sightings=seen, expectations=[], unresolved=[], patio=[], now=now, tz=timezone.utc, camera="laptop")
    assert "probably Juniper (my guess" in " ".join(reader.summarize_street(**args))
    text = " ".join(reader.summarize_street(**args, room_visit=visit()["carbon"]))
    assert "On the laptop in the last 10 minutes: Juniper (from the face)." in text
    assert "my guess" not in text and "unfamiliar person" not in text and "dog" in text


def test_diagnostics_tell_an_unread_row_from_no_visit(monkeypatch, caplog):
    from orion.situational.context import _resolve_presence_and_identity_ask

    here = {"state": "present", "since_sec": 60.0, "row_updated_at": datetime.now(timezone.utc)}
    monkeypatch.setattr(situation_mod, "fetch_presence_resolved",
                        lambda ids, *, max_age_seconds: PresenceResolution("carbon", here, True))
    cfg = SimpleNamespace(perception_stream_ids=["carbon"], perception_stream_id="carbon",
                          identity_ask_max_presence_age_seconds=300)
    for visits, want, since in ((None, "unread", 60.0), ({}, "no_fresh_row", 60.0), ({}, "writer_silent", 3600.0),
                                (visit(), "face", 60.0), (visit("someone I don't know", None), "unknown_person", 60.0)):
        here["since_sec"] = since
        monkeypatch.setattr(situation_mod, "fetch_room_visits", lambda v=visits: v)
        diag = SimpleNamespace(provider_status={}, provider_errors={})
        asyncio.run(_resolve_presence_and_identity_ask(cfg, diag, allow_identity_ask=False))
        assert diag.provider_status["perception_who"] == want
        assert diag.provider_status.get("perception_who_row") == (visits["carbon"].ref if visits else None)
        assert "perception_who_face" not in diag.provider_status      # this row has no face reading
    read = {"carbon": replace(visit()["carbon"], reading="fits score=0.61 lead=0.004")}
    monkeypatch.setattr(situation_mod, "fetch_room_visits", lambda: read)
    diag = SimpleNamespace(provider_status={}, provider_errors={})
    asyncio.run(_resolve_presence_and_identity_ask(cfg, diag, allow_identity_ask=False))
    assert diag.provider_status["perception_who_face"] == "fits score=0.61 lead=0.004"
    assert sum("writer_silent" in r.message for r in caplog.records) == 1
