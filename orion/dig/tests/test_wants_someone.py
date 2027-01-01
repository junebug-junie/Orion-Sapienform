"""A want can be about somebody, and wait for them, only while they matter (design 2026-12-30-someone-else-is-here, section 5). Invented rows."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.dig import someone, wants as W
from orion.dig.tests.test_wants import T
from orion.dig.tests.test_wants_life import do, hold, s, say  # noqa: F401
from orion.person_model.resolve import People
from orion.schemas.orion_want import check_wait_for

SAM = "person-sam"


@pytest.fixture
def town(monkeypatch):
    rows = [{"person_id": p, "display_name": d, "role": r, "status": st, "merged_into": m, "said_name": n}
            for p, d, r, st, m, n in ((SAM, "", "other", "met", None, "Sam Quill"), ("person-sam2", "", "other", "met", SAM, None),
                                      ("person-vesh", "", "other", "met", None, "Vesh"), ("person-juniper", "Juniper", "interlocutor", "active", None, None))]
    events = [{"event_id": "someoneev_1", "person_id": SAM, "action": "matters", "because": "the boat", "cites": [], "at": T, "look_on": T + timedelta(days=28)}]
    monkeypatch.setattr(someone, "require_ready", lambda runner: None)
    monkeypatch.setattr(someone, "read_people", lambda runner: People(rows, []))
    monkeypatch.setattr(someone, "read_events", lambda runner: events)
    return events


def wait(s, wid, who):  # noqa: F811
    return do(s, "wait", wid, "--until", f"someone:{who}", "--because", "they said they would answer")


def test_a_want_about_somebody_who_matters_and_waiting_for_them(s, town):  # noqa: F811
    wid = say(s)
    hold(s, wid, f"someone:{SAM}")
    assert s.events[-1]["about"] == [f"someone:{SAM}"]
    wait(s, wid, SAM)
    assert s.events[-1]["wait_for"] == f"someone:{SAM}"
    wait(s, wid, "person-sam2")  # an id that was joined to them is them


@pytest.mark.parametrize("who,why", [("person-vesh", "not said that"), ("person-nobody", "nobody on record"), ("person-juniper", "juniper-chat")])
def test_nobody_else_can_be_waited_for_and_nothing_is_kept(s, town, who, why):  # noqa: F811
    wid = say(s)
    hold(s, wid, "project:town")
    n = len(s.events)
    with pytest.raises(W.WantError, match=why):
        wait(s, wid, who)
    with pytest.raises(W.WantError, match=why):
        hold(s, wid, f"someone:{who}")
    assert len(s.events) == n


def test_somebody_let_go_can_not_be_waited_for(s, town):  # noqa: F811
    town.append({"event_id": "someoneev_2", "person_id": SAM, "action": "let_go", "because": "x", "cites": [], "at": T + timedelta(hours=1)})
    wid = say(s)
    hold(s, wid, "project:town")
    with pytest.raises(W.WantError, match="not said that"):
        wait(s, wid, SAM)


def test_the_words_of_a_plan():
    assert check_wait_for(f"someone:{SAM}") == f"someone:{SAM}"
    for bad in ("someone:", "someone:a b", "someone:" + "x" * 57):
        with pytest.raises(ValueError):
            check_wait_for(bad)
        with pytest.raises(W.WantError):
            W.parse_until(bad)
