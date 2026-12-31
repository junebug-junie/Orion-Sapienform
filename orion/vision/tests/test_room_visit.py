from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.temporal_self import TemporalSelfFrameV1
from orion.temporal_self.stance_cue import project_stance_cue
from orion.vision.room_visit import current_visits, label_open_company, who_words

NOW = datetime(2026, 12, 23, 19, 30, tzinfo=timezone.utc)


def who(*people, unknown=0, usual="juniper"):
    now = {"people": [{"name": n, "basis": b} for n, b in people], "unknown": unknown, "prior_dominant": usual}
    # The whole visit says something else: it is never said as now.
    return {"people": [{"name": "Juniper", "basis": "named"}], "unknown": 3, "prior_dominant": usual, "now": now}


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


def test_a_visit_says_which_row_it_came_from_and_whether_the_face_was_only_held():
    w = who(("Juniper", "face"))
    w["now"]["face"] = {"verdict": "fits", "held": True}
    got = current_visits([{**row(w=w), "session_id": "carbon-1"}], NOW)["carbon"]
    assert got.held and got.ref == "carbon-1@2026-12-23T19:29:30+00:00"
    assert not current_visits([row()], NOW)["carbon"].held


def test_a_visit_carries_how_near_a_tie_the_face_was():
    w = who(("Juniper", "face"))
    w["now"]["face"] = {"verdict": "fits", "score": 0.612, "lead": 0.004, "newest": 0.603, "newest_lead": None, "held": False}
    assert current_visits([row(w=w)], NOW)["carbon"].reading == "fits score=0.612 lead=0.004 newest=0.603"
    w["now"]["face"].update(lead=0.0, held=True)       # a lead of exactly zero is a number, not a missing one
    assert current_visits([row(w=w)], NOW)["carbon"].reading == "fits score=0.612 lead=0.0 newest=0.603 held"
    assert current_visits([row()], NOW)["carbon"].reading == ""


@pytest.mark.parametrize("lead, newest, fit", [
    (0.005, 0.1, "near_tie"), (0.048, 0.1, "near_tie"), (0.05, 0.1, "clear"), (0.2, 0.01, "clear"), (None, 0.1, "unmeasured"),
    (0.08, -0.06, "near_tie"), (0.08, 0.0, "near_tie"), (0.08, None, "unmeasured")])       # the newest faces fit somebody else better
def test_a_face_that_barely_leads_is_a_near_tie(lead, newest, fit):
    w = who(("Juniper", "face"))
    w["now"]["face"] = {"verdict": "fits", "score": 0.67, "lead": lead, "newest_lead": newest}
    got = current_visits([row(w=w)], NOW)["carbon"]
    assert got.face_fit == fit and got.near_tie is (fit != "clear")
    w["now"]["people"][0]["basis"] = "named"          # a name Juniper gave does not lean on the face
    got = current_visits([row(w=w)], NOW)["carbon"]
    assert got.near_tie is False and got.face_fit == ""


def test_a_row_without_now_says_nothing():
    whole = {k: v for k, v in who(("Juniper", "face")).items() if k != "now"}
    assert who_words(whole) == ("", None, False) and current_visits([row(w=whole)], NOW) == {}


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
    assert "Someone has been in front of the laptop since 11:37, now Juniper (from the face) [arc:a1]." in cue(arc())[1]
    assert "since 11:37, now someone I don't know [arc:a1]" in cue(arc(), who(unknown=1))[1]
    assert "now Juniper (probably) and someone I don't know [arc:a1]" in cue(arc(), who(("Juniper", "prior"), unknown=1))[1]


def test_only_an_open_unlabelled_company_arc_of_that_camera_is_labelled():
    for a in (arc(status="closed"), arc(label="Juniper"), arc(ref="cam0"), arc(kind="strain")):
        before = frame(a)
        assert label_open_company(before, current_visits([row()], NOW)) == before
    stored = frame(arc())
    label_open_company(stored, current_visits([row()], NOW))
    assert stored["arcs_today"][0]["subject_label"] == ""      # the stored frame is not touched
