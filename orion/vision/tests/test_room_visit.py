from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.temporal_self import TemporalSelfFrameV1
from orion.temporal_self.stance_cue import project_stance_cue
from orion.vision.room_visit import current_visits, label_open_company, who_words

NOW = datetime(2026, 12, 23, 19, 30, tzinfo=timezone.utc)


def who(*people, unknown=0, usual="juniper"):
    return {"people": [{"name": n, "basis": b} for n, b in people], "unknown": unknown, "prior_dominant": usual,
            "face": {"last_at": str(NOW - timedelta(minutes=2))}}


@pytest.mark.parametrize("stored, words, basis, several", [
    (who(("Juniper", "face")), "Juniper (from the face)", "face", False),
    (who(("Juniper", "prior")), "Juniper (probably)", "prior", False),
    (who(("Juniper", "named")), "Juniper", "named", False),
    (who(unknown=1), "someone I don't know", None, False),
    (who(("Juniper", "prior"), unknown=2), "Juniper (probably) and 2 people I don't know", "prior", True),
    (who(("Sibling", "named")), "someone else", None, False),                       # never another person's name
    (who(("Juniper", "face"), ("Sibling", "likely")), "Juniper (from the face) and someone else", "face", True),
    (who(("Juniper", "a-new-ground")), "someone else", None, False),                # an unknown ground is not a name
    (who(), "", None, False), (None, "", None, False), ("not json", "", None, False)])
def test_words_keep_their_ground_and_name_only_the_usual_person(stored, words, basis, several):
    assert who_words(stored) == (words, basis, several)
    assert who_words(json.dumps(stored)) == (words, basis, several)


def row(stream="carbon", age=30, w=None):
    return {"stream_id": stream, "started_at": NOW - timedelta(hours=1), "updated_at": NOW - timedelta(seconds=age),
            "who": w or who(("Juniper", "face"))}


def test_a_row_the_writer_stopped_refreshing_says_nothing():
    assert current_visits([row(age=299)], NOW)["carbon"].seen
    assert current_visits([row(age=301)], NOW) == {}
    assert not current_visits([row(w=who(("Juniper", "prior")))], NOW)["carbon"].seen


def test_a_face_seen_long_ago_is_a_guess_again():
    old = {**who(("Juniper", "face")), "face": {"last_at": str(NOW - timedelta(minutes=31))}}
    for w in (old, {**old, "face": None}):
        v = current_visits([row(w=w)], NOW)["carbon"]
        assert v.words == "Juniper (probably)" and not v.seen


@pytest.mark.parametrize("ground", ["named", "matched"])
def test_an_old_name_or_match_does_not_cover_whoever_sits_there_now(ground):
    def words(minutes, verdict=None):
        w = {"people": [{"name": "Juniper", "basis": ground, "last_at": str(NOW - timedelta(minutes=minutes))}],
             "unknown": 0, "prior_dominant": "juniper", "face": {"verdict": verdict, "last_at": str(NOW)}}
        return current_visits([row(w=w)], NOW)["carbon"]

    assert words(29).basis == ground and words(29, "misfit").basis == ground
    assert words(31).words == "Juniper (probably)" and not words(31).seen
    assert words(31, "fits").words == "Juniper (from the face)"
    assert words(31, "misfit").words == "someone I don't know"


def arc(status="open", label="", kind="company", ref="carbon"):
    return {"arc_id": "a1", "kind": kind, "subject_ref": ref, "subject_label": label, "began_at": "2026-12-23T18:37:00Z",
            "last_seen_at": "2026-12-23T19:20:00Z", "status": status, **({"ended_at": "2026-12-23T19:20:00Z"} if status == "closed" else {})}


def frame(a):
    return {"frame_id": "f", "day_id": "2026-12-23", "as_of": "2026-12-23T19:27:00Z", "day_phase": "midday",
            "active_by_kind": {"company": a} if a["status"] == "open" else {}, "arcs_today": [a]}


def cue(a, w=None):
    out = label_open_company(frame(a), current_visits([row(w=w)], NOW))
    TemporalSelfFrameV1.model_validate(out)
    return out, project_stance_cue(out, NOW).text


def test_the_day_cue_says_who_and_on_what_ground():
    assert "Juniper (from the face) has been in front of the laptop since 11:37 [arc:a1]." in cue(arc())[1]
    assert "Someone I don't know has been in front of the laptop" in cue(arc(), who(unknown=1))[1]
    assert "Juniper (probably) and someone I don't know have been" in cue(arc(), who(("Juniper", "prior"), unknown=1))[1]


def test_only_an_open_unlabelled_company_arc_of_that_camera_is_labelled():
    for a in (arc(status="closed"), arc(label="Juniper"), arc(ref="cam0"), arc(kind="strain")):
        before = frame(a)
        assert label_open_company(before, current_visits([row()], NOW)) == before
    stored = frame(arc())
    label_open_company(stored, current_visits([row()], NOW))
    assert stored["arcs_today"][0]["subject_label"] == ""      # the stored frame is not touched
