from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.vision.room_arrival_look import (
    LookRateLimiter,
    format_foveal_question,
    hedged_person_hint,
    look_face_verdict_possible,
    pick_arrival_event_id,
)


def test_look_face_verdict_possible() -> None:
    assert look_face_verdict_possible("probable") == 1.0
    assert look_face_verdict_possible("possible") == 1.0
    assert look_face_verdict_possible("unsure") == 0.0
    assert look_face_verdict_possible("no_face") == 0.0


def test_hedge_never_stronger_than_verdict() -> None:
    # Score must not appear in prose (situation.py / Orion PR #4627 r2 q9).
    assert hedged_person_hint(state="possible", subject="juniper", score=0.53, enrolled_subject="juniper") == (
        "possibly Juniper"
    )
    assert "0.53" not in hedged_person_hint(
        state="possible", subject="juniper", score=0.53, enrolled_subject="juniper"
    )
    assert hedged_person_hint(state="probable", subject="juniper", score=0.61, enrolled_subject="juniper").startswith(
        "probably Juniper"
    )
    assert hedged_person_hint(state="possible", subject="stranger", score=0.4, enrolled_subject="juniper") == "a person"
    assert hedged_person_hint(state="unsure", subject="juniper", score=0.2, enrolled_subject="juniper") == "a person"


def test_foveal_question_is_identity_blind() -> None:
    q = format_foveal_question("possibly Juniper")
    assert "Juniper" not in q
    assert "Describe what the person in this frame is doing" in q


def test_one_look_per_event_dedupe() -> None:
    looked = {"a1"}
    assert pick_arrival_event_id(["a1", "a2"], already_looked=looked) == "a2"
    assert pick_arrival_event_id(["a1"], already_looked=looked) is None


def test_rate_limit_cap_and_cooldown() -> None:
    t0 = datetime(2026, 11, 3, 14, 0, tzinfo=timezone.utc)
    lim = LookRateLimiter(max_per_day=2, cooldown_sec=1800, now=t0)
    assert lim.check().allowed
    lim.record(t0)
    assert not lim.check(now=t0 + timedelta(minutes=5)).allowed
    assert lim.check(now=t0 + timedelta(minutes=31)).allowed
    lim.record(t0 + timedelta(minutes=31))
    assert not lim.check(now=t0 + timedelta(hours=1)).allowed