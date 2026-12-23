"""The laptop webcam (stream carbon) goes dark often and on purpose (2026-12-22).

Lid closed, asleep, offline, camera held by a call, or paused by Juniper: in
every one the laptop publishes no picture, so its presence row simply stops
being updated (services/orion-vision-retina/tests/test_eye_state.py pins that
half). These tests pin what Orion is then told: a frozen row is "no current
visual read", never "Juniper is in view" and never "Juniper is gone".
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.situational import context as situation_mod
from orion.situational.context import build_situation_for_ctx, hub_settings_to_runtime_namespace
from orion.situational.perception_reader import StreetSummary, fetch_presence_resolved

NOW = datetime.now(timezone.utc)
SCENE = "A desk and a chair are visible."


class _Engine:
    """Answers the one presence query with the given rows."""

    def __init__(self, rows):
        self.rows = rows

    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, *_a, **_k):
        return SimpleNamespace(all=lambda: self.rows)


def _row(stream, state, age_sec, subject="juniper"):
    blob = {"state": state, "since_sec": 1200.0, "last_seen_sec": 0.0, "subject": subject,
            "identity_confirmed": subject == "juniper"}
    return (stream, blob, NOW - timedelta(seconds=age_sec))


@pytest.fixture
def prompt(monkeypatch):
    """rows -> the Situation text, through the real presence resolver."""
    situation_mod._SITUATION_CACHE.clear()

    async def _ask(*_a, **_k):
        return True

    monkeypatch.setattr(situation_mod, "try_claim_identity_ask", _ask)
    monkeypatch.setattr(situation_mod, "fetch_latest_percept",
                        lambda **_: {"scene_summary": SCENE, "observed_at": NOW - timedelta(seconds=60)})
    monkeypatch.setattr(situation_mod, "fetch_street_summary", lambda sid, *, tz_name: StreetSummary(sid, [], True))
    monkeypatch.setattr(situation_mod, "fetch_camera_eyes", lambda *a, **k: None)

    def run(rows):
        monkeypatch.setattr(situation_mod, "fetch_presence_resolved",
                            lambda ids, *, max_age_seconds: fetch_presence_resolved(
                                ids, max_age_seconds=max_age_seconds, engine=_Engine(rows)))
        off = {f"ORION_SITUATION_{k}_ENABLED": False for k in ("WEATHER", "AFFECT", "CURIOSITY", "REVERIE", "CABINET")}
        ns = hub_settings_to_runtime_namespace(SimpleNamespace(**off))
        ns.orion_situation_runtime_enabled = False
        _brief, frag = asyncio.run(build_situation_for_ctx({"session_id": "laptop"}, ns))
        return str(frag.get("compact_text") or "")

    yield run
    situation_mod._SITUATION_CACHE.clear()


GONE_WORDS = ("gone", "left", "absent", "stepped out", "nobody", "no one", "walked off")


@pytest.mark.parametrize("office", [None, ("absent", 5), ("absent", 7200)])
def test_dark_laptop_is_no_read_never_in_view_and_never_gone(prompt, office):
    rows = [_row("carbon", "present", 3600)]
    if office:
        rows.append(_row("cam0", *office, subject=None))
    text = prompt(rows)
    assert "in view for" not in text
    assert "no current visual read" in text
    assert not [w for w in GONE_WORDS if w in text.lower()]


def test_dark_laptop_does_not_hide_her_at_the_office_camera(prompt):
    text = prompt([_row("carbon", "present", 3600), _row("cam0", "present", 5)])
    assert text.count("Juniper has been in view for") == 1


def test_empty_office_does_not_hide_her_at_the_laptop(prompt):
    text = prompt([_row("carbon", "present", 5), _row("cam0", "absent", 5, subject=None)])
    assert "Juniper has been in view for" in text
    assert "no current visual read" not in text


def test_both_cameras_seeing_her_reads_as_one_person(prompt):
    text = prompt([_row("carbon", "present", 5), _row("cam0", "present", 6)])
    assert text.count("in view for") == 1


def test_no_camera_description_presumes_who_is_at_the_laptop():
    from orion.situational.camera_eyes import DEFAULT_CAMERA_DESCRIPTIONS
    assert "whoever" in DEFAULT_CAMERA_DESCRIPTIONS["carbon"]["view"]


def test_the_laptop_stops_counting_as_live_after_two_minutes():
    from orion.situational.camera_eyes import CameraEye, build_senses
    eyes = [CameraEye(s, NOW - timedelta(days=3), NOW - timedelta(seconds=180)) for s in ("carbon", "cam0")]
    got = {s.stream_id: s.status for s in build_senses(eyes, now=NOW, tz=timezone.utc, live_max_age_seconds=900)}
    assert got == {"carbon": "not_seeing", "cam0": "live"}


def test_an_old_caption_says_its_age_not_just_now():
    from orion.situational.street_material import street_caption_line
    def line(sec):
        cap = {"narrative": "A person types.", "observed_at": NOW - timedelta(seconds=sec)}
        return street_caption_line([cap], camera="laptop camera", now=NOW)
    assert line(20) == "On the laptop camera just now: A person types."
    # The same words as every other age in the brief (Orion, PR #5747 question 12).
    from orion.situational.context import _recency_phrase
    for sec in (20, 60, 100, 119, 780):
        assert line(sec).startswith(f"On the laptop camera {_recency_phrase(sec)}: "), sec
    assert line(780) == "On the laptop camera 13 min ago: A person types."
